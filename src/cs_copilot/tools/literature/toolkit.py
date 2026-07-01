#!/usr/bin/env python
# coding: utf-8
"""
Literature retrieval toolkit: DOI -> metadata + open-access full text.
"""

import logging
import os
import re
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from agno.tools.toolkit import Toolkit

from cs_copilot.storage import S3, OutputOperation, scoped_artifact_path

from .base import DEFAULT_TIMEOUT, LiteratureError, ValidationError, normalize_doi, request_bytes
from .crossref_client import CrossrefClient
from .pmc_client import PmcClient
from .types import DownloadResult, PaperMetadata
from .unpaywall_client import UnpaywallClient

logger = logging.getLogger(__name__)

_LITERATURE_ARTIFACT_DIR = "literature"
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_doi_filename(doi: str) -> str:
    return _UNSAFE_FILENAME_RE.sub("_", doi)


class LiteratureToolkit(Toolkit):
    """Retrieves bibliographic metadata and open-access full text for papers by DOI.

    Metadata comes from CrossRef. Full text is resolved through Unpaywall's
    best open-access location first, falling back to the PubMed Central
    open-access subset (DOI -> PMID -> PMC -> OA package) when Unpaywall has
    no location, mirroring
    https://github.com/mbvolkoff/download_oajournals.
    """

    def __init__(
        self,
        email: Optional[str] = None,
        ncbi_api_key: Optional[str] = None,
        name: str = "literature_toolkit",
        **toolkit_kwargs,
    ):
        self.email = email or os.environ.get("LITERATURE_CONTACT_EMAIL")
        ncbi_api_key = ncbi_api_key or os.environ.get("NCBI_API_KEY")

        self.crossref = CrossrefClient(email=self.email)
        self.unpaywall = UnpaywallClient(email=self.email) if self.email else None
        self.pmc = PmcClient(api_key=ncbi_api_key)

        instructions = toolkit_kwargs.pop(
            "instructions",
            "Literature retrieval toolkit. Fetches CrossRef metadata and "
            "open-access full text for papers identified by DOI.",
        )
        super().__init__(name=name, instructions=instructions, **toolkit_kwargs)
        self.register(self.fetch_metadata)
        self.register(self.find_open_access_location)
        self.register(self.download_paper)
        self.register(self.fetch_papers)

    def fetch_metadata(self, doi: str) -> Dict[str, Any]:
        """
        Fetch bibliographic metadata for a DOI from CrossRef.

        Args:
            doi: Digital Object Identifier, with or without a URL/``doi:`` prefix.

        Returns:
            Dict with title, authors, journal, year, abstract, type, url.

        Raises:
            ValidationError: If the DOI is malformed.
            NotFound: If CrossRef has no record for the DOI.
        """

        return asdict(self.crossref.fetch_metadata(doi))

    def find_open_access_location(self, doi: str) -> Dict[str, Any]:
        """
        Resolve the best open-access full-text location for a DOI via Unpaywall.

        Args:
            doi: Digital Object Identifier.

        Returns:
            Dict with is_oa, pdf_url, host_type, license, landing_page_url.

        Raises:
            ValidationError: If no contact email is configured for Unpaywall.
            NotFound: If Unpaywall has no record for the DOI.
        """

        if self.unpaywall is None:
            raise ValidationError(
                "Unpaywall lookups require a contact email; set LITERATURE_CONTACT_EMAIL "
                "or pass email= when constructing LiteratureToolkit."
            )
        return asdict(self.unpaywall.find_oa_location(doi))

    def download_paper(
        self,
        doi: str,
        output_dir: Optional[str] = None,
        session_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Download the open-access full text for a DOI and save it to storage.

        Tries Unpaywall's best OA location first, then falls back to the PMC
        open-access subset. CrossRef metadata is attached whenever available,
        even if no full text could be retrieved.

        Args:
            doi: Digital Object Identifier.
            output_dir: Optional subfolder under the literature artifact area.
            session_state: Optional agent session state for output-path scoping.

        Returns:
            Dict with success, source, file_path, file_format, metadata, error.
        """

        result = self._download_paper(doi, output_dir=output_dir, session_state=session_state)
        return asdict(result)

    def fetch_papers(
        self,
        dois: List[str],
        output_dir: Optional[str] = None,
        session_state: Optional[Dict[str, Any]] = None,
        wait_seconds: float = 0.34,
    ) -> Dict[str, Any]:
        """
        Download full text for many DOIs, pausing between requests to stay polite to APIs.

        Args:
            dois: DOIs to fetch.
            output_dir: Optional subfolder under the literature artifact area.
            session_state: Optional agent session state for output-path scoping.
            wait_seconds: Minimum delay between successive DOI downloads.

        Returns:
            Dict with per-DOI results and summary counts (requested, succeeded, failed).
        """

        results: List[Dict[str, Any]] = []
        for index, doi in enumerate(dois):
            if index > 0:
                time.sleep(wait_seconds)
            try:
                result = self._download_paper(
                    doi, output_dir=output_dir, session_state=session_state
                )
            except LiteratureError as exc:
                result = DownloadResult(doi=str(doi), success=False, error=str(exc))
            results.append(asdict(result))

        succeeded = sum(1 for r in results if r["success"])
        return {
            "results": results,
            "requested": len(dois),
            "succeeded": succeeded,
            "failed": len(dois) - succeeded,
        }

    def _download_paper(
        self,
        doi: str,
        *,
        output_dir: Optional[str],
        session_state: Optional[Dict[str, Any]],
    ) -> DownloadResult:
        clean_doi = normalize_doi(doi)

        metadata: Optional[PaperMetadata] = None
        try:
            metadata = self.crossref.fetch_metadata(clean_doi)
        except LiteratureError as exc:
            logger.info("CrossRef metadata lookup failed for %s: %s", clean_doi, exc)

        content, suffix, source = self._resolve_fulltext(clean_doi)

        if content is None:
            return DownloadResult(
                doi=clean_doi,
                success=False,
                metadata=metadata,
                error="No open-access full text found via Unpaywall or PMC.",
            )

        rel_path = scoped_artifact_path(
            f"{_safe_doi_filename(clean_doi)}{suffix}",
            OutputOperation.REPORTS,
            _LITERATURE_ARTIFACT_DIR,
            *([output_dir] if output_dir else []),
            session_state=session_state,
            workflow_slug="literature",
        )
        with S3.open(rel_path, "wb") as handle:
            handle.write(content)

        return DownloadResult(
            doi=clean_doi,
            success=True,
            source=source,
            file_path=S3.path(rel_path),
            file_format=suffix.lstrip("."),
            metadata=metadata,
        )

    def _resolve_fulltext(self, clean_doi: str):
        if self.unpaywall is not None:
            try:
                location = self.unpaywall.find_oa_location(clean_doi)
            except LiteratureError as exc:
                logger.info("Unpaywall lookup failed for %s: %s", clean_doi, exc)
                location = None
            if location and location.pdf_url:
                try:
                    content = request_bytes(
                        location.pdf_url, timeout=DEFAULT_TIMEOUT, max_retries=3
                    )
                    return content, ".pdf", "unpaywall"
                except LiteratureError as exc:
                    logger.info("Unpaywall PDF download failed for %s: %s", clean_doi, exc)

        try:
            fulltext = self.pmc.fetch_fulltext(clean_doi)
        except LiteratureError as exc:
            logger.info("PMC fallback failed for %s: %s", clean_doi, exc)
            fulltext = None

        if not fulltext:
            return None, None, None

        if ".pdf" in fulltext:
            return fulltext[".pdf"], ".pdf", "pmc"
        suffix, content = next(iter(fulltext.items()))
        return content, suffix, "pmc"
