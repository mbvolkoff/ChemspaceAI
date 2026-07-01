#!/usr/bin/env python
# coding: utf-8
"""
Literature retrieval toolkit package.

Provides DOI -> bibliographic metadata (CrossRef) and DOI -> open-access
full text (Unpaywall, falling back to PubMed Central) through
``LiteratureToolkit``.
"""

import logging

from .base import DownloadError, LiteratureError, NotFound, RateLimited, ValidationError
from .crossref_client import CrossrefClient
from .pmc_client import PmcClient
from .toolkit import LiteratureToolkit
from .types import DownloadResult, OALocation, PaperMetadata
from .unpaywall_client import UnpaywallClient

logger = logging.getLogger(__name__)

__all__ = [
    # Toolkit
    "LiteratureToolkit",
    # Source clients
    "CrossrefClient",
    "UnpaywallClient",
    "PmcClient",
    # Types
    "PaperMetadata",
    "OALocation",
    "DownloadResult",
    # Exceptions
    "LiteratureError",
    "NotFound",
    "ValidationError",
    "RateLimited",
    "DownloadError",
]
