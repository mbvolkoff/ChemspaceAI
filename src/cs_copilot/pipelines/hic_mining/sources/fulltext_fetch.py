#!/usr/bin/env python
# coding: utf-8
"""
Orchestrates open-access full-text retrieval for a resolved SourceId:
Europe PMC full-text XML first (clean sections/tables), falling back to
an Unpaywall-located OA PDF. Every fetch is cached to disk keyed by
source_id so re-running the pipeline never re-fetches a document.

Respects the polite pool: all outbound requests carry ``contact_email``
where the API supports it (Unpaywall `email=`, Europe PMC has no such
param). Callers are expected to space out requests (see
HicConfig.rate_limit_delay_seconds) — this module does not itself
rate-limit beyond a single per-call delay applied by id_resolution.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

from ..schemas import SourceId
from . import europepmc, unpaywall
from .cache import cache_path, read_cached, write_cached

logger = logging.getLogger(__name__)


@dataclass
class FetchResult:
    fetched_path: Optional[Path]
    content_type: str  # "xml" | "pdf" | "none"
    oa_status: Optional[str]
    supplementary_zip_path: Optional[Path] = None


def _try_fetch_supplementary(
    source: SourceId, *, cache_dir: Path, timeout_seconds: float
) -> Optional[Path]:
    """Best-effort fetch of a PMC article's supplementary materials zip.

    HIC/purification numbers frequently live in SI rather than the main
    article body. Only available for PMC-sourced entries (see
    europepmc.fetch_supplementary_files); returns None otherwise, including
    on any fetch error — SI is a bonus, never a reason to fail the entry.
    """
    if not source.pmcid:
        return None

    source_id = f"{source.source_type}:{source.value}"
    zip_path = cache_path(cache_dir, source_id, ".suppl.zip")
    cached = read_cached(zip_path)
    if cached:
        return zip_path

    try:
        zip_bytes = europepmc.fetch_supplementary_files(
            source.pmcid, timeout_seconds=timeout_seconds
        )
    except requests.RequestException as exc:
        logger.warning(f"Failed to fetch supplementary files for {source_id}: {exc}")
        return None

    if not zip_bytes:
        return None
    write_cached(zip_path, zip_bytes)
    return zip_path


def fetch_fulltext(
    source: SourceId,
    *,
    cache_dir: Path,
    contact_email: Optional[str],
    timeout_seconds: float = 30.0,
) -> FetchResult:
    """Fetch open-access full text (+ supplementary materials, when available)
    for a resolved source, caching everything to disk.

    Returns a FetchResult with fetched_path=None and content_type="none"
    if no open-access route is available — the caller records this as
    processing_state.status='no_fulltext' rather than treating it as an error.
    """
    source_id = f"{source.source_type}:{source.value}"
    suppl_path = _try_fetch_supplementary(
        source, cache_dir=cache_dir, timeout_seconds=timeout_seconds
    )

    xml_path = cache_path(cache_dir, source_id, ".xml")
    cached_xml = read_cached(xml_path)
    if cached_xml:
        return FetchResult(
            fetched_path=xml_path,
            content_type="xml",
            oa_status=source.oa_status,
            supplementary_zip_path=suppl_path,
        )

    pdf_path = cache_path(cache_dir, source_id, ".pdf")
    cached_pdf = read_cached(pdf_path)
    if cached_pdf:
        return FetchResult(
            fetched_path=pdf_path,
            content_type="pdf",
            oa_status=source.oa_status,
            supplementary_zip_path=suppl_path,
        )

    xml_text = europepmc.fetch_fulltext_xml(
        pmcid=source.pmcid, pmid=source.pmid, timeout_seconds=timeout_seconds
    )
    if xml_text:
        write_cached(xml_path, xml_text.encode("utf-8"))
        return FetchResult(
            fetched_path=xml_path,
            content_type="xml",
            oa_status=source.oa_status,
            supplementary_zip_path=suppl_path,
        )

    pdf_url = source.pdf_url
    if not pdf_url and source.doi and contact_email:
        pdf_url = unpaywall.find_oa_pdf_url(
            source.doi, contact_email=contact_email, timeout_seconds=timeout_seconds
        )

    if pdf_url:
        try:
            response = requests.get(pdf_url, timeout=timeout_seconds)
            response.raise_for_status()
            write_cached(pdf_path, response.content)
            return FetchResult(
                fetched_path=pdf_path,
                content_type="pdf",
                oa_status=source.oa_status,
                supplementary_zip_path=suppl_path,
            )
        except requests.RequestException as exc:
            logger.warning(f"Failed to fetch OA PDF for {source_id}: {exc}")

    return FetchResult(
        fetched_path=None,
        content_type="none",
        oa_status=source.oa_status,
        supplementary_zip_path=suppl_path,
    )
