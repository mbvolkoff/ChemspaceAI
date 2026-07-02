#!/usr/bin/env python
# coding: utf-8
"""
On-disk fetch cache shared by all full-text source fetchers, keyed by
source_id, so re-running the pipeline never re-fetches a document.
"""

import hashlib
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def cache_path(cache_dir: Path, source_id: str, suffix: str) -> Path:
    """Return the on-disk cache path for a given source_id + file suffix."""
    digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:16]
    safe_id = "".join(c if c.isalnum() else "_" for c in source_id)[:60]
    fetch_dir = cache_dir / "fulltext"
    fetch_dir.mkdir(parents=True, exist_ok=True)
    return fetch_dir / f"{safe_id}_{digest}{suffix}"


def read_cached(path: Path) -> Optional[bytes]:
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    return None


def write_cached(path: Path, content: bytes) -> None:
    path.write_bytes(content)
    logger.debug(f"Cached fetch result: {path}")
