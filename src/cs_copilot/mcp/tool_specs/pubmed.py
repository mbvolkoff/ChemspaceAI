"""PubMed literature search MCP tool specs."""

from __future__ import annotations

from typing import List

from ..facades.pubmed import pubmed_search_facade
from ..tool_adapter import ToolSpec

SPECS: List[ToolSpec] = [
    ToolSpec(
        mcp_name="search_pubmed_papers",
        toolkit_factory=pubmed_search_facade,
        method="search_pubmed_papers",
        summary=(
            "Search PubMed (NCBI E-utilities) for papers matching a query and fetch "
            "title/journal/date/authors/DOI/abstract into a CSV. Defaults to a "
            "VHH/nanobody hydrophobic-interaction-chromatography (HIC) literature "
            "query; pass an explicit query for anything else."
        ),
        read_only=False,
        open_world=False,
        run_in_worker_process=True,
        worker_timeout_s=600.0,
    ),
]
