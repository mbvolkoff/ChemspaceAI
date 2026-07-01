#!/usr/bin/env python
# coding: utf-8
"""
Shared exceptions, DOI normalization, and a retrying HTTP helper used by
every literature source client (CrossRef, Unpaywall, PMC).
"""

import logging
import re
import time
from typing import Any, Dict, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT: Tuple[float, float] = (10.0, 30.0)  # (connect, read) seconds


class LiteratureError(Exception):
    """Base exception for literature retrieval operations."""

    pass


class NotFound(LiteratureError):
    """Requested DOI or resource does not exist at this source."""

    pass


class RateLimited(LiteratureError):
    """Source rate-limited the request after all retries were exhausted."""

    pass


class ValidationError(LiteratureError):
    """Invalid input, e.g. a malformed DOI or missing required configuration."""

    pass


class DownloadError(LiteratureError):
    """Network or server error while fetching metadata or full text."""

    pass


_DOI_PREFIX_RE = re.compile(r"^\s*(https?://(dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")


def normalize_doi(doi: str) -> str:
    """Strip common DOI prefixes (URL, ``doi:``) and validate the remainder.

    Args:
        doi: Raw DOI, optionally prefixed with a resolver URL or ``doi:``.

    Returns:
        The bare DOI, e.g. ``10.1038/s41586-021-03819-2``.

    Raises:
        ValidationError: If *doi* is empty or does not match the DOI syntax.
    """

    if not doi or not isinstance(doi, str):
        raise ValidationError("DOI must be a non-empty string")

    cleaned = _DOI_PREFIX_RE.sub("", doi.strip()).strip().strip("/")
    if not _DOI_RE.match(cleaned):
        raise ValidationError(f"'{doi}' does not look like a valid DOI")
    return cleaned


def request_with_retries(
    method: str,
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: Tuple[float, float] = DEFAULT_TIMEOUT,
    max_retries: int = 3,
) -> requests.Response:
    """Issue an HTTP request with exponential-backoff retries.

    Retries on network errors, 429 (honoring ``Retry-After`` when present),
    and 5xx responses. Maps a final 404 to :class:`NotFound` and a final 429
    to :class:`RateLimited` so callers can distinguish "doesn't exist" from
    "try again later".
    """

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            response = requests.request(
                method, url, params=params, headers=headers, timeout=timeout
            )
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                raise DownloadError(f"Request to {url} failed: {exc}") from exc
            wait = 2**attempt
            logger.warning("Request to %s failed (%r); retrying in %ss", url, exc, wait)
            time.sleep(wait)
            continue

        if response.status_code == 404:
            raise NotFound(f"Resource not found: {url}")

        if response.status_code == 429:
            if attempt == max_retries - 1:
                raise RateLimited(f"Rate limited by {url}")
            retry_after = response.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else 2**attempt
            logger.warning("Rate limited by %s; retrying in %ss", url, wait)
            time.sleep(wait)
            continue

        if response.status_code >= 500:
            if attempt == max_retries - 1:
                response.raise_for_status()
            wait = 2**attempt
            logger.warning(
                "Server error %s from %s; retrying in %ss", response.status_code, url, wait
            )
            time.sleep(wait)
            continue

        response.raise_for_status()
        return response

    raise DownloadError(f"Request to {url} failed after {max_retries} attempts: {last_exc}")


def request_json(url: str, **kwargs: Any) -> Dict[str, Any]:
    """``GET`` *url* with retries and return the decoded JSON body."""

    return request_with_retries("GET", url, **kwargs).json()


def request_bytes(url: str, **kwargs: Any) -> bytes:
    """``GET`` *url* with retries and return the raw response body."""

    return request_with_retries("GET", url, **kwargs).content
