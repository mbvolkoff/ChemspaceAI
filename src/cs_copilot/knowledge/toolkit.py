#!/usr/bin/env python
# coding: utf-8
"""
Retrieval surface over the shared knowledge core.

``KnowledgeRetrievalToolkit.search_corpus`` is the read-only tool used both by
the Research agent and (later) the QSARIA report step to pull supporting context
from a corpus. Ingestion (upload/DOI/web) is a separate toolkit — this one only
reads.
"""

import logging
from typing import Any, Dict, Optional

from agno.tools.toolkit import Toolkit

from .store import default_knowledge_store

logger = logging.getLogger(__name__)

_DEFAULT_NAMESPACE = "hic"


class KnowledgeRetrievalToolkit(Toolkit):
    """Search an embedded document corpus (RAG retrieval)."""

    def __init__(self, namespace: str = _DEFAULT_NAMESPACE) -> None:
        super().__init__("knowledge_retrieval_toolkit")
        self._namespace = namespace
        self.register(self.search_corpus)

    def search_corpus(
        self,
        query: str,
        namespace: Optional[str] = None,
        max_results: int = 10,
    ) -> Dict[str, Any]:
        """Retrieve the most relevant passages from an embedded document corpus.

        Use this to ground answers (or supplement a report) in source documents
        rather than relying on model memory. Each hit includes the passage text,
        its source name, and metadata — always cite these back to the user.

        Args:
            query: natural-language search query.
            namespace: which corpus to search (defaults to this toolkit's
                namespace). Examples: "hic" (mined nanobody papers), or a
                session-scoped uploaded corpus.
            max_results: maximum number of passages to return.
        """
        target = namespace or self._namespace
        try:
            store = default_knowledge_store(target)
            hits = store.search(query, max_results=max_results)
            return {"hits": hits, "count": len(hits), "namespace": target}
        except Exception as exc:  # noqa: BLE001 - surface as chat-visible error, not a crash
            logger.exception("search_corpus failed for namespace=%s", target)
            return {"error": f"Corpus search failed: {exc}", "namespace": target}
