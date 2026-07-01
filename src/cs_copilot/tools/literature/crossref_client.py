#!/usr/bin/env python
# coding: utf-8
"""
CrossRef metadata client.
"""

import logging
import re
from typing import Any, Dict, Optional, Tuple

from .base import DEFAULT_TIMEOUT, normalize_doi, request_json
from .types import PaperMetadata

logger = logging.getLogger(__name__)

CROSSREF_WORKS_URL = "https://api.crossref.org/works/{doi}"

_TAG_RE = re.compile(r"<[^>]+>")


class CrossrefClient:
    """Fetches bibliographic metadata for a DOI from the CrossRef REST API."""

    def __init__(
        self,
        email: Optional[str] = None,
        timeout: Tuple[float, float] = DEFAULT_TIMEOUT,
        max_retries: int = 3,
    ):
        self.email = email
        self.timeout = timeout
        self.max_retries = max_retries

    def _headers(self) -> Dict[str, str]:
        agent = "cs_copilot-literature-toolkit/1.0"
        if self.email:
            agent += f" (mailto:{self.email})"
        return {"User-Agent": agent}

    def fetch_metadata(self, doi: str) -> PaperMetadata:
        """Fetch title, authors, journal, year, and abstract for *doi*.

        Raises:
            NotFound: If CrossRef has no record for the DOI.
            DownloadError: On persistent network or server failures.
        """

        clean_doi = normalize_doi(doi)
        url = CROSSREF_WORKS_URL.format(doi=clean_doi)
        payload = request_json(
            url, headers=self._headers(), timeout=self.timeout, max_retries=self.max_retries
        )
        message = payload.get("message", {})
        return _paper_metadata_from_crossref(clean_doi, message)


def _paper_metadata_from_crossref(doi: str, message: Dict[str, Any]) -> PaperMetadata:
    title_list = message.get("title") or []
    authors = []
    for author in message.get("author", []) or []:
        name = " ".join(part for part in (author.get("given"), author.get("family")) if part)
        if name:
            authors.append(name)

    container = message.get("container-title") or []

    year = None
    date_parts = (
        message.get("published-print")
        or message.get("published-online")
        or message.get("published")
        or {}
    ).get("date-parts")
    if date_parts and date_parts[0]:
        year = date_parts[0][0]

    abstract = message.get("abstract")
    if abstract:
        # CrossRef wraps abstracts in JATS-like tags; strip them for plain text.
        abstract = _TAG_RE.sub("", abstract).strip()

    return PaperMetadata(
        doi=doi,
        title=title_list[0] if title_list else None,
        authors=authors,
        journal=container[0] if container else None,
        year=year,
        abstract=abstract or None,
        type=message.get("type"),
        url=message.get("URL"),
        source="crossref",
    )
