#!/usr/bin/env python
# coding: utf-8
"""
Download and parse the PLAbDab-nano bulk dataset.

Confirmed by direct inspection (2026-07-02) that the web app at
opig.stats.ox.ac.uk/webapps/plabdab-nano/ is a client-side DataTables view
over the same CSV served at the download URLs below — there is no separate
API or per-entry endpoint with richer data. The CSV header is:

    source,model,type,cdr_lengths,cdr_sequences,sequence,ID,definition,
    reference_authors,reference_title,organism,update_date,targets_mentioned

``source`` is the origin database (GenBank/SAbDab/TheraSAbDab), not a
literature identifier — there is no DOI/PMID/patent column. Paper resolution
is handled separately in ``id_resolution.py`` via title+author search.
"""

import csv
import gzip
import logging
from pathlib import Path
from typing import Iterator, Literal

import requests

from ..schemas import PlabdabEntry

logger = logging.getLogger(__name__)

_BASE_URL = "https://opig.stats.ox.ac.uk/webapps/plabdab-nano/static/downloads"
_DATASETS = {"all": "all_sequences", "vhh": "vhh_sequences", "vnar": "vnar_sequences"}

REQUIRED_COLUMNS = {
    "source",
    "type",
    "sequence",
    "ID",
    "definition",
    "reference_authors",
    "reference_title",
    "organism",
    "update_date",
    "targets_mentioned",
}


class PlabdabSchemaError(ValueError):
    """Raised when the downloaded CSV doesn't match the expected column set."""


class PlabdabDownloadError(RuntimeError):
    """Raised when the PLAbDab-nano download response isn't valid gzip data."""


def fetch_plabdab_csv(
    cache_dir: Path,
    dataset: Literal["all", "vhh", "vnar"] = "all",
    *,
    timeout_seconds: float = 60.0,
) -> Path:
    """Download (or reuse a cached copy of) the PLAbDab-nano bulk CSV.

    Returns the path to the decompressed .csv file.
    """
    if dataset not in _DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; must be one of {sorted(_DATASETS)}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    gz_path = cache_dir / f"{_DATASETS[dataset]}.csv.gz"
    csv_path = cache_dir / f"{_DATASETS[dataset]}.csv"
    tmp_path = cache_dir / f"{_DATASETS[dataset]}.csv.tmp"

    if csv_path.exists():
        if csv_path.stat().st_size > 0:
            logger.info(f"Using cached PLAbDab-nano CSV: {csv_path}")
            return csv_path
        # A previous run left a corrupt/truncated cache file (e.g. crashed
        # mid-write) — don't trust it, remove it and re-download.
        logger.warning(f"Cached PLAbDab-nano CSV {csv_path} is empty; re-downloading")
        csv_path.unlink()

    url = f"{_BASE_URL}/{_DATASETS[dataset]}.csv.gz"
    logger.info(f"Downloading PLAbDab-nano dataset: {url}")
    response = requests.get(url, timeout=timeout_seconds)
    response.raise_for_status()
    content = response.content

    if content.startswith(b"\x1f\x8b"):
        # Genuinely still gzip-compressed bytes (e.g. requests did NOT
        # transparently decode Content-Encoding, or the server sent the raw
        # file as application/octet-stream) — decompress it ourselves.
        gz_path.write_bytes(content)
        decompressed = gzip.decompress(content)
        tmp_path.write_bytes(decompressed)
    elif content.lstrip()[:6] == b"source":
        # The server advertises Content-Encoding: gzip on a text/csv
        # resource, and requests/urllib3 already transparently decompressed
        # it before handing us .content — there's nothing left to unzip.
        # (Confirmed via production incident: the file's declared
        # content-type is text/csv, not application/gzip — nginx is gzip-
        # compressing a plain-text response for transport, not serving a
        # pre-gzipped archive.)
        tmp_path.write_bytes(content)
    else:
        # Neither valid gzip nor recognizable CSV — something is actually
        # wrong (proxy/captive-portal interception, unexpected error page).
        preview = content[:200].decode("utf-8", errors="replace")
        raise PlabdabDownloadError(
            f"Downloaded content from {url} is neither gzip data nor the expected CSV "
            f"(got {len(content)} bytes, content-type={response.headers.get('content-type')!r}). "
            f"This may mean outbound network access to opig.stats.ox.ac.uk is blocked or "
            f"intercepted (e.g. a proxy/firewall). Response preview: {preview!r}"
        )

    # Only make the final path visible once the full content is written —
    # a crash mid-write must never leave a truncated/empty file at csv_path
    # (that's exactly what caused a previous cached-empty-file incident).
    tmp_path.replace(csv_path)
    return csv_path


def iter_plabdab_entries(csv_path: Path) -> Iterator[PlabdabEntry]:
    """Parse the cached CSV into PlabdabEntry records, skipping malformed rows."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(set(reader.fieldnames)):
            missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
            raise PlabdabSchemaError(
                f"PLAbDab CSV missing expected columns: {sorted(missing)}. "
                f"Found: {reader.fieldnames}"
            )

        for row in reader:
            plabdab_id = (row.get("ID") or row.get("model") or "").strip()
            sequence = (row.get("sequence") or "").strip()
            origin_db = (row.get("source") or "").strip()
            chain_type = (row.get("type") or "").strip()

            if not plabdab_id or not sequence:
                logger.warning(f"Skipping PLAbDab row with missing id/sequence: {row}")
                continue
            if origin_db not in ("GenBank", "SAbDab", "TheraSAbDab"):
                logger.warning(
                    f"Skipping PLAbDab row with unknown source db {origin_db!r}: {plabdab_id}"
                )
                continue

            yield PlabdabEntry(
                plabdab_id=plabdab_id,
                origin_db=origin_db,
                chain_type=chain_type,
                sequence=sequence,
                definition=row.get("definition") or None,
                reference_authors=row.get("reference_authors") or None,
                reference_title=row.get("reference_title") or None,
                organism=row.get("organism") or None,
                update_date=row.get("update_date") or None,
                targets_mentioned=row.get("targets_mentioned") or None,
            )
