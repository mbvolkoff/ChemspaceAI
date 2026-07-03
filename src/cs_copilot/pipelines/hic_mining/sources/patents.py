#!/usr/bin/env python
# coding: utf-8
"""
Patent full-text retrieval — STUB.

No patent-sourced entries exist in the current PLAbDab-nano bulk export
(confirmed by direct inspection: `source` is one of GenBank/SAbDab/
TheraSAbDab only). This module is a documented placeholder for when a
source of patent-derived PLAbDab entries is identified (e.g. Google Patents,
EPO OPS, or Lens); ``schema.sql``'s ``source_type`` check constraint already
allows ``'patent'`` for forward-compatibility.
"""

from typing import Optional


def fetch_patent_fulltext(patent_no: str, *, timeout_seconds: float = 30.0) -> Optional[str]:
    """Not implemented — see module docstring."""
    raise NotImplementedError(
        "Patent full-text retrieval is out of scope for v1: no patent-sourced "
        "entries exist in the current PLAbDab-nano bulk export."
    )
