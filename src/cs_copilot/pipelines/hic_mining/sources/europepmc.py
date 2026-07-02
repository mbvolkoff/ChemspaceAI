#!/usr/bin/env python
# coding: utf-8
"""
Europe PMC full-text retrieval — preferred over PDF for OA biomedical works
since it returns clean XML with sections/tables intact.
"""

import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"


def fetch_fulltext_xml(
    *,
    pmcid: Optional[str] = None,
    pmid: Optional[str] = None,
    timeout_seconds: float = 30.0,
) -> Optional[str]:
    """Fetch full-text XML from Europe PMC for a PMC or PubMed id.

    Returns None if unavailable (not OA on Europe PMC, no full text).
    """
    if pmcid:
        src, ident = "PMC", pmcid if pmcid.startswith("PMC") else f"PMC{pmcid}"
    elif pmid:
        src, ident = "MED", pmid
    else:
        return None

    url = f"{_BASE_URL}/{src}/{ident}/fullTextXML"
    response = requests.get(url, timeout=timeout_seconds)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.text


def fetch_supplementary_files(
    pmcid: str,
    *,
    timeout_seconds: float = 60.0,
) -> Optional[bytes]:
    """Fetch a PMC article's supplementary materials as a raw zip archive.

    HIC/purification numbers frequently live in SI rather than the main
    article body. Confirmed empirically against the real API: the endpoint
    is ``/{id}/supplementaryFiles`` with NO source prefix (unlike
    fullTextXML's ``/{source}/{id}/...``), and only works for PMC-sourced
    ids — there is no equivalent for PMID-only (MED) entries.

    Returns None if unavailable (no SI, not OA, or not a PMC id).
    """
    ident = pmcid if pmcid.startswith("PMC") else f"PMC{pmcid}"
    url = f"{_BASE_URL}/{ident}/supplementaryFiles"
    response = requests.get(url, timeout=timeout_seconds)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.content
