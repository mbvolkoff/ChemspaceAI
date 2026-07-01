#!/usr/bin/env python
# coding: utf-8
"""
Shared dataclasses for the literature retrieval toolkit.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PaperMetadata:
    """Bibliographic metadata for a single DOI."""

    doi: str
    title: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    journal: Optional[str] = None
    year: Optional[int] = None
    abstract: Optional[str] = None
    type: Optional[str] = None
    url: Optional[str] = None
    source: str = "crossref"


@dataclass
class OALocation:
    """Best known open-access full-text location for a DOI."""

    doi: str
    is_oa: bool
    pdf_url: Optional[str] = None
    host_type: Optional[str] = None
    license: Optional[str] = None
    landing_page_url: Optional[str] = None
    source: str = "unpaywall"


@dataclass
class DownloadResult:
    """Outcome of a full-text download attempt for one DOI."""

    doi: str
    success: bool
    source: Optional[str] = None
    file_path: Optional[str] = None
    file_format: Optional[str] = None
    metadata: Optional[PaperMetadata] = None
    error: Optional[str] = None
