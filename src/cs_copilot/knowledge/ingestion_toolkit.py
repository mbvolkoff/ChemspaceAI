#!/usr/bin/env python
# coding: utf-8
"""
Ingestion surface: pull documents into a corpus (the write side of RAG).

``ingest_doi`` fetches a paper's open-access full text by DOI and embeds it into
the session's corpus so it becomes searchable via ``search_corpus``. It reuses
the HIC pipeline's open-access fetch machinery already on main
(``sources.fulltext_fetch`` → Europe PMC XML / Unpaywall OA PDF, cached to disk)
rather than a second HTTP client stack, and the shared ingestion pipeline
(extract → chunk → embed). Retrieval lives in the separate
``KnowledgeRetrievalToolkit``; this toolkit only writes.
"""

import logging
import re
from typing import Any, Dict, Optional

from agno.tools.toolkit import Toolkit

from .ingestion import DocumentIngestor
from .store import default_knowledge_store

logger = logging.getLogger(__name__)

_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", re.IGNORECASE)


def _normalize_doi(doi: str) -> str:
    """Strip common DOI URL / scheme prefixes down to a bare ``10.x/...`` DOI."""
    return _DOI_PREFIX_RE.sub("", (doi or "").strip()).strip().rstrip("/")


def _active_namespace(session_state: Optional[Dict[str, Any]]) -> Optional[str]:
    """The session's active corpus namespace the app set into session state."""
    try:
        return (session_state or {}).get("research", {}).get("active_namespace")
    except Exception:  # noqa: BLE001 - malformed state must not break ingestion
        return None


class CorpusIngestionToolkit(Toolkit):
    """Add documents to the session's RAG corpus (currently: by DOI)."""

    def __init__(self, namespace: Optional[str] = None) -> None:
        super().__init__("corpus_ingestion_toolkit")
        self._namespace = namespace
        self.register(self.ingest_doi)

    def ingest_doi(
        self,
        doi: str,
        namespace: Optional[str] = None,
        session_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fetch a paper's open-access full text by DOI and add it to the corpus.

        Resolves the DOI to open-access full text (Europe PMC / Unpaywall),
        downloads it, and embeds it into the session's corpus so the user can
        then ask about it (via search_corpus) or cite it in a report. Only
        open-access papers can be ingested; closed-access DOIs return an error.

        Args:
            doi: the paper DOI (bare ``10.x/...`` or a full doi.org URL).
            namespace: corpus to ingest into. Omit to use the session's corpus.
        """
        doi = _normalize_doi(doi)
        if not doi:
            return {"error": "No DOI provided."}

        target = namespace or self._namespace or _active_namespace(session_state)
        if not target:
            return {
                "error": "No active corpus for this session; upload a paper or "
                "start a chat session before ingesting by DOI."
            }

        # Imported here so a missing optional `hic` extra doesn't break import.
        from cs_copilot.pipelines.hic_mining.config import HicConfig, HicConfigError
        from cs_copilot.pipelines.hic_mining.schemas import SourceId
        from cs_copilot.pipelines.hic_mining.sources.fulltext_fetch import fetch_fulltext

        try:
            config = HicConfig.from_env()
            config.require_postgres()
            config.require_contact_email()
        except HicConfigError as exc:
            return {"error": str(exc)}

        try:
            # match_confidence=1.0: the DOI was given directly, not fuzzily
            # resolved from a title, so there is no matching uncertainty.
            source = SourceId(source_type="doi", value=doi, doi=doi, match_confidence=1.0)
            config.cache_dir.mkdir(parents=True, exist_ok=True)
            result = fetch_fulltext(
                source,
                cache_dir=config.cache_dir,
                contact_email=config.contact_email,
                timeout_seconds=config.request_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - surface as chat-visible error
            logger.exception("ingest_doi fetch failed for %s", doi)
            return {"error": f"Failed to fetch full text for DOI {doi}: {exc}"}

        if result.fetched_path is None:
            return {
                "error": f"No open-access full text found for DOI {doi} "
                "(the paper may be closed-access).",
                "doi": doi,
            }

        try:
            store = default_knowledge_store(target)
            outcome = DocumentIngestor(store).ingest_path(
                result.fetched_path,
                name=doi,
                source="doi",
                extra_metadata={"doi": doi, "oa_status": result.oa_status or ""},
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("ingest_doi embedding failed for %s", doi)
            return {"error": f"Failed to ingest DOI {doi}: {exc}", "doi": doi}

        # Make the just-ingested corpus the one search_corpus reads by default.
        if isinstance(session_state, dict):
            session_state.setdefault("research", {})["active_namespace"] = target

        return {
            "doi": doi,
            "document": outcome.document,
            "chunks": outcome.chunks,
            "namespace": target,
            "content_type": result.content_type,
            "oa_status": result.oa_status,
            "message": f"Ingested DOI {doi} ({outcome.chunks} chunks). "
            "You can now ask about it or cite it in a report.",
        }
