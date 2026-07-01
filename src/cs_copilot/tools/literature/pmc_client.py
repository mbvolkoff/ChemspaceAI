#!/usr/bin/env python
# coding: utf-8
"""
PubMed Central open-access fallback client.

Adapted from https://github.com/mbvolkoff/download_oajournals
(``scripts/get_papers_by_doi.py``): walks DOI -> PMID -> PMC ID through NCBI
E-utilities, then resolves the PMC open-access package through
``oa.fcgi``. Unlike the reference script, package bytes are returned in
memory (and PDFs/NXML are extracted from the ``.tar.gz`` bundle) instead of
being written to the local filesystem, so the caller can hand them to the
project's storage layer.
"""

import io
import logging
import re
import tarfile
from typing import Dict, Optional, Tuple

from .base import DEFAULT_TIMEOUT, DownloadError, NotFound, request_bytes, request_json

logger = logging.getLogger(__name__)

EUTILS_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
OA_SERVICE_URL = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"

# NCBI moved the OA bulk files under /pub/pmc/deprecated/ and dropped FTP
# access in favor of HTTPS, but oa.fcgi still returns the old ftp:// path.
_LEGACY_FTP_PREFIX = "ftp://ftp.ncbi.nlm.nih.gov/pub/pmc/"
_LEGACY_HTTPS_PREFIX = "https://ftp.ncbi.nlm.nih.gov/pub/pmc/deprecated/"

_HREF_RE = re.compile(r'href="([^"]+)"')


class PmcClient:
    """Resolves a DOI to full-text bytes via the PubMed Central OA subset."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: Tuple[float, float] = DEFAULT_TIMEOUT,
        max_retries: int = 3,
    ):
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries

    def _params(self, **extra: str) -> Dict[str, str]:
        params = dict(extra)
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def doi_to_pmc_id(self, doi: str) -> Optional[str]:
        """Return the numeric PMC id (without the ``PMC`` prefix) for *doi*, or None."""

        esearch_url = f"{EUTILS_BASE_URL}esearch.fcgi"
        data = request_json(
            esearch_url,
            params=self._params(db="pubmed", term=f"{doi}[doi]", retmode="json"),
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        pmid_list = data.get("esearchresult", {}).get("idlist") or []
        if not pmid_list:
            logger.info("DOI %s not found in PubMed", doi)
            return None
        pmid = pmid_list[0]

        elink_url = f"{EUTILS_BASE_URL}elink.fcgi"
        link_data = request_json(
            elink_url,
            params=self._params(dbfrom="pubmed", db="pmc", id=pmid, retmode="json"),
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        try:
            return link_data["linksets"][0]["linksetdbs"][0]["links"][0]
        except (KeyError, IndexError):
            logger.info("No PMC record linked to PMID %s (DOI %s)", pmid, doi)
            return None

    def fetch_oa_package_url(self, pmc_id: str) -> str:
        """Return the download URL of the OA package for *pmc_id*."""

        full_id = pmc_id if pmc_id.upper().startswith("PMC") else f"PMC{pmc_id}"
        response_text = request_bytes(
            OA_SERVICE_URL,
            params=self._params(id=full_id),
            timeout=self.timeout,
            max_retries=self.max_retries,
        ).decode("utf-8", errors="replace")
        match = _HREF_RE.search(response_text)
        if not match:
            raise NotFound(f"PMC OA service returned no package for {full_id}")
        return match.group(1)

    def download_package(self, href_url: str) -> bytes:
        download_url = href_url.replace(_LEGACY_FTP_PREFIX, _LEGACY_HTTPS_PREFIX)
        return request_bytes(download_url, timeout=self.timeout, max_retries=self.max_retries)

    def fetch_fulltext(self, doi: str) -> Optional[Dict[str, bytes]]:
        """Return ``{".pdf"/".nxml": bytes}`` for the DOI's PMC OA package, or None."""

        pmc_id = self.doi_to_pmc_id(doi)
        if not pmc_id:
            return None

        href_url = self.fetch_oa_package_url(pmc_id)
        content = self.download_package(href_url)
        filename = href_url.rsplit("/", 1)[-1]

        if filename.lower().endswith((".tar.gz", ".tgz")):
            return _extract_from_tarball(content)

        suffix = f".{filename.rsplit('.', 1)[-1].lower()}" if "." in filename else ".bin"
        return {suffix: content}


def _extract_from_tarball(content: bytes) -> Dict[str, bytes]:
    extracted: Dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            lower_name = member.name.lower()
            if lower_name.endswith(".pdf") and ".pdf" not in extracted:
                handle = tar.extractfile(member)
                if handle:
                    extracted[".pdf"] = handle.read()
            elif lower_name.endswith(".nxml") and ".nxml" not in extracted:
                handle = tar.extractfile(member)
                if handle:
                    extracted[".nxml"] = handle.read()

    if not extracted:
        raise DownloadError("PMC package did not contain a PDF or NXML full-text file")
    return extracted
