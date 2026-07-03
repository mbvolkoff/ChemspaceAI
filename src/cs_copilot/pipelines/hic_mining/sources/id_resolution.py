#!/usr/bin/env python
# coding: utf-8
"""
Resolve a PLAbDab entry's source paper to a canonical identifier via
OpenAlex title+author search.

The bulk PLAbDab-nano CSV carries no DOI/PMID/patent number — only free-text
``reference_title``/``reference_authors``. OpenAlex's ``search`` param does
fuzzy full-text matching over title/abstract, so we take the top hit and
sanity-check it against the title (token overlap) and first author's surname
before accepting it, to avoid resolving to the wrong paper.

No patent-sourced entries exist in the current PLAbDab-nano bulk export, so
there is no patent resolution path here (see patents.py stub).
"""

import logging
import re
import time
from typing import List, Optional

import requests

from ..schemas import PlabdabEntry, SourceId

logger = logging.getLogger(__name__)

_OPENALEX_WORKS_URL = "https://api.openalex.org/works"
_TITLE_MATCH_THRESHOLD = 0.6

# OpenAlex rate-limits anonymous/unauthenticated requests aggressively and
# returns 503 under load ("Anonymous search is temporarily rate-limited due
# to heavy load. Please retry shortly...") — retry with backoff before
# giving up, since a single 503 doesn't mean the entry is unresolvable.
_MAX_RETRIES = 3
_RETRY_BACKOFF_BASE_SECONDS = 1.0
_RETRIABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class UnresolvableSourceError(Exception):
    """Raised when no confident OpenAlex match is found for a PLAbDab entry."""


def _get_with_retry(url: str, *, params: dict, timeout_seconds: float) -> "requests.Response":
    last_exc: Optional[Exception] = None
    for attempt in range(_MAX_RETRIES):
        try:
            response = requests.get(url, params=params, timeout=timeout_seconds)
        except requests.RequestException as exc:
            last_exc = exc
        else:
            if response.status_code not in _RETRIABLE_STATUS_CODES:
                return response
            last_exc = requests.HTTPError(
                f"{response.status_code} {response.reason}", response=response
            )

        if attempt < _MAX_RETRIES - 1:
            delay = _RETRY_BACKOFF_BASE_SECONDS * (2**attempt)
            logger.warning(
                f"OpenAlex request failed (attempt {attempt + 1}/{_MAX_RETRIES}): "
                f"{last_exc}; retrying in {delay:.0f}s"
            )
            time.sleep(delay)

    raise last_exc


def _normalize_title(title: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", title.lower())
    return [t for t in tokens if len(t) > 2]


def _title_similarity(a: str, b: str) -> float:
    """Jaccard similarity over normalized word tokens."""
    tokens_a, tokens_b = set(_normalize_title(a)), set(_normalize_title(b))
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _first_author_surname(reference_authors: Optional[str]) -> Optional[str]:
    if not reference_authors:
        return None
    first = reference_authors.split(";")[0].strip()
    # "Yu,C." -> "Yu"
    return first.split(",")[0].strip() or None


def resolve_source_id(
    entry: PlabdabEntry,
    *,
    contact_email: Optional[str],
    openalex_api_key: Optional[str] = None,
    timeout_seconds: float = 30.0,
    rate_limit_delay_seconds: float = 0.5,
) -> SourceId:
    """Resolve entry.reference_title/reference_authors to a SourceId via OpenAlex.

    Raises UnresolvableSourceError if no confident match is found (missing
    title, no results, or the best candidate fails the similarity check).
    """
    if not entry.reference_title:
        raise UnresolvableSourceError(f"{entry.plabdab_id}: no reference_title to resolve against")

    params = {"search": entry.reference_title, "per_page": 5}
    if contact_email:
        params["mailto"] = contact_email
    if openalex_api_key:
        params["api_key"] = openalex_api_key

    response = _get_with_retry(_OPENALEX_WORKS_URL, params=params, timeout_seconds=timeout_seconds)
    time.sleep(rate_limit_delay_seconds)
    response.raise_for_status()
    results = response.json().get("results", [])

    if not results:
        raise UnresolvableSourceError(f"{entry.plabdab_id}: no OpenAlex results for title search")

    surname = _first_author_surname(entry.reference_authors)
    best, best_score = None, 0.0
    for work in results:
        title = work.get("title") or work.get("display_name") or ""
        score = _title_similarity(entry.reference_title, title)
        if surname:
            authorships = work.get("authorships") or []
            author_names = " ".join(
                (a.get("author") or {}).get("display_name", "") for a in authorships
            ).lower()
            if surname.lower() in author_names:
                score += 0.15
        if score > best_score:
            best, best_score = work, score

    if best is None or best_score < _TITLE_MATCH_THRESHOLD:
        raise UnresolvableSourceError(
            f"{entry.plabdab_id}: best OpenAlex candidate score {best_score:.2f} "
            f"below threshold {_TITLE_MATCH_THRESHOLD}"
        )

    ids = best.get("ids") or {}
    doi = (best.get("doi") or "").removeprefix("https://doi.org/") or None
    pmid_url = ids.get("pmid")
    pmid = pmid_url.rsplit("/", 1)[-1] if pmid_url else None
    pmcid = ids.get("pmcid")

    open_access = best.get("open_access") or {}
    best_oa_location = best.get("best_oa_location") or {}

    if doi:
        source_type, value = "doi", doi
    elif pmid:
        source_type, value = "pmid", pmid
    elif pmcid:
        source_type, value = "pmcid", pmcid
    else:
        source_type, value = "unknown", best.get("id", entry.plabdab_id)

    return SourceId(
        source_type=source_type,
        value=value,
        doi=doi,
        pmid=pmid,
        pmcid=pmcid,
        oa_status=open_access.get("oa_status"),
        pdf_url=best_oa_location.get("pdf_url"),
        match_confidence=min(best_score, 1.0),
    )
