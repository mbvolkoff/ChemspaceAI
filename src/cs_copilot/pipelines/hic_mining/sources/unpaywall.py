#!/usr/bin/env python
# coding: utf-8
"""
Unpaywall fallback for locating an open-access PDF when Europe PMC has no
full-text XML for a work.
"""

import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_BASE_URL = "https://api.unpaywall.org/v2"


def find_oa_pdf_url(
    doi: str, *, contact_email: str, timeout_seconds: float = 30.0
) -> Optional[str]:
    """Return an open-access PDF URL for a DOI, or None if unavailable."""
    if not doi:
        return None
    url = f"{_BASE_URL}/{doi}"
    response = requests.get(url, params={"email": contact_email}, timeout=timeout_seconds)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    data = response.json()

    best_location = data.get("best_oa_location") or {}
    if best_location.get("url_for_pdf"):
        return best_location["url_for_pdf"]

    for location in data.get("oa_locations") or []:
        if location.get("url_for_pdf"):
            return location["url_for_pdf"]

    return None
