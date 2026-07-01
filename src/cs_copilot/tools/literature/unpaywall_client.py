#!/usr/bin/env python
# coding: utf-8
"""
Unpaywall open-access location client.
"""

import logging
from typing import Tuple

from .base import DEFAULT_TIMEOUT, ValidationError, normalize_doi, request_json
from .types import OALocation

logger = logging.getLogger(__name__)

UNPAYWALL_API_URL = "https://api.unpaywall.org/v2/{doi}"


class UnpaywallClient:
    """Resolves the best open-access full-text location for a DOI via Unpaywall.

    Unpaywall's API requires a contact email on every request (their usage
    policy for the free tier); requests without one are rejected.
    """

    def __init__(
        self, email: str, timeout: Tuple[float, float] = DEFAULT_TIMEOUT, max_retries: int = 3
    ):
        if not email or "@" not in email:
            raise ValidationError(
                "Unpaywall requires a contact email (set email= or LITERATURE_CONTACT_EMAIL)"
            )
        self.email = email
        self.timeout = timeout
        self.max_retries = max_retries

    def find_oa_location(self, doi: str) -> OALocation:
        """Look up the best open-access location for *doi*.

        Raises:
            NotFound: If Unpaywall has no record for the DOI.
            DownloadError: On persistent network or server failures.
        """

        clean_doi = normalize_doi(doi)
        url = UNPAYWALL_API_URL.format(doi=clean_doi)
        payload = request_json(
            url,
            params={"email": self.email},
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        best = payload.get("best_oa_location") or {}
        return OALocation(
            doi=clean_doi,
            is_oa=bool(payload.get("is_oa")),
            pdf_url=best.get("url_for_pdf") or best.get("url"),
            host_type=best.get("host_type"),
            license=best.get("license"),
            landing_page_url=best.get("url_for_landing_page"),
            source="unpaywall",
        )
