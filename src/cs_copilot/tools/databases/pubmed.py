#!/usr/bin/env python
# coding: utf-8
"""
PubMed literature search toolkit (NCBI E-utilities via Biopython's Bio.Entrez).

Searches PubMed for papers matching a query and fetches title/journal/date/
authors/DOI/abstract for the matching PMIDs, saved to a CSV. The default query
targets VHH/nanobody hydrophobic interaction chromatography (HIC) literature,
which is a useful literature-discovery complement to the plabdab-seeded
``hic_mining`` pipeline (that pipeline processes a fixed seed list of known
references; this tool finds *new* candidate PMIDs by keyword search), but any
PubMed query can be passed.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

import pandas as pd
from agno.tools.toolkit import Toolkit

from cs_copilot.storage import S3
from cs_copilot.tools.io.session_memory import (
    register_session_object,
    update_state_targets,
)

logger = logging.getLogger(__name__)

DEFAULT_QUERY = (
    '(VHH[Title/Abstract] OR nanobody[Title/Abstract] OR "single domain antibody"[Title/Abstract] '
    'OR "single-domain antibody"[Title/Abstract]) '
    'AND (HIC[Title/Abstract] OR "hydrophobic interaction chromatography"[Title/Abstract])'
)

DEFAULT_MAX_RESULTS = 200
EFETCH_BATCH_SIZE = 200  # PMIDs per efetch call
REQUESTS_PER_SEC_NO_KEY = 3  # NCBI limit without an API key
REQUESTS_PER_SEC_WITH_KEY = 10  # NCBI limit with an API key

_RESULT_COLUMNS = [
    "pmid",
    "title",
    "journal",
    "pub_date",
    "authors",
    "doi",
    "url",
    "abstract",
]


class PubmedSearchError(Exception):
    """Exception raised for PubMed-search related errors."""


def _write_csv(df: pd.DataFrame, path: str) -> str:
    with S3.open(path, "w") as handle:
        df.to_csv(handle, index=False)
    return S3.path(path)


def _write_text(lines: List[str], path: str) -> str:
    with S3.open(path, "w") as handle:
        handle.write("\n".join(lines) + ("\n" if lines else ""))
    return S3.path(path)


def _default_output_path(query: str) -> str:
    stem = "".join(c if c.isalnum() else "_" for c in query[:40]).strip("_") or "pubmed"
    return f"pubmed/{stem}_results.csv"


def _search_pubmed(query: str, max_results: int) -> tuple[List[str], int]:
    """Return (pmids, total_count) for a PubMed query via Entrez.esearch."""
    from Bio import Entrez  # deferred: network dependency only needed here

    handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results, sort="relevance")
    try:
        record = Entrez.read(handle)
    finally:
        handle.close()
    return list(record["IdList"]), int(record["Count"])


def _extract_doi(record: Dict[str, Any]) -> Optional[str]:
    for aid in record.get("AID", []):
        if aid.endswith("[doi]"):
            return aid.replace(" [doi]", "")
    return None


def _fetch_records(pmids: List[str], requests_per_sec: float) -> List[Dict[str, Any]]:
    """Fetch Medline records for a list of PMIDs, batched and rate-limited."""
    from Bio import Entrez, Medline  # deferred: same as _search_pubmed

    delay = 1.0 / requests_per_sec
    records: List[Dict[str, Any]] = []
    for i in range(0, len(pmids), EFETCH_BATCH_SIZE):
        batch = pmids[i : i + EFETCH_BATCH_SIZE]
        handle = Entrez.efetch(db="pubmed", id=batch, rettype="medline", retmode="text")
        try:
            records.extend(Medline.parse(handle))
        finally:
            handle.close()
        logger.info("PubMed: fetched %d/%d records", min(i + EFETCH_BATCH_SIZE, len(pmids)), len(pmids))
        if i + EFETCH_BATCH_SIZE < len(pmids):
            time.sleep(delay)
    return records


def _records_to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for record in records:
        pmid = record.get("PMID")
        rows.append(
            {
                "pmid": pmid,
                "title": record.get("TI"),
                "journal": record.get("JT"),
                "pub_date": record.get("DP"),
                "authors": "; ".join(record.get("AU", [])),
                "doi": _extract_doi(record),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
                "abstract": record.get("AB"),
            }
        )
    return pd.DataFrame(rows, columns=_RESULT_COLUMNS)


class PubmedSearchToolkit(Toolkit):
    """
    Search PubMed (NCBI E-utilities) for literature matching a query.

    Fetches title/journal/date/authors/DOI/abstract for matching PMIDs and
    saves them to a CSV. The default query targets VHH/nanobody HIC
    literature, but any PubMed query string can be passed.
    """

    def __init__(self) -> None:
        super().__init__("pubmed_search")
        self.register(self.search_pubmed_papers)

    def search_pubmed_papers(
        self,
        query: str = DEFAULT_QUERY,
        max_results: int = DEFAULT_MAX_RESULTS,
        output_csv: Optional[str] = None,
        save_urls_txt: bool = False,
        urls_output: Optional[str] = None,
        contact_email: Optional[str] = None,
        api_key: Optional[str] = None,
        agent: Optional[Any] = None,
        session_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Search PubMed and fetch metadata for matching papers.

        Args:
            query: PubMed search query (E-utilities syntax). Defaults to a
                VHH/nanobody AND hydrophobic-interaction-chromatography (HIC)
                query.
            max_results: Max PMIDs to fetch, ranked by relevance.
            output_csv: Where to write the results CSV; defaults under
                ``pubmed/``.
            save_urls_txt: When True, also save a plain-text list of article
                URLs (one per line) alongside the CSV.
            urls_output: Explicit path for the URL list; only used when
                ``save_urls_txt`` is True.
            contact_email: Contact email sent to NCBI per their usage policy
                (not otherwise used). Falls back to the ``CONTACT_EMAIL`` env
                var, then a placeholder.
            api_key: Optional NCBI API key, raising the rate limit from
                3 req/sec to 10 req/sec. Falls back to the ``NCBI_API_KEY``
                env var.
            agent: Owning agent, auto-injected by Agno; used to publish the
                results into shared session state for downstream agents.
            session_state: Shared session state auto-injected by Agno.

        Returns:
            A dict with ``output_csv``, ``total_count`` (all PubMed matches),
            ``fetched_count`` (rows actually retrieved), and timing info. The
            ``file`` key mirrors ``output_csv`` so the UI download convention
            applies, and the result path is registered in session state under
            ``data_file_paths["pubmed_results_path"]``.
        """
        started_at = time.monotonic()
        if max_results <= 0:
            raise PubmedSearchError(f"max_results must be a positive integer, got {max_results!r}")

        from Bio import Entrez  # deferred: network dependency only needed here

        Entrez.email = contact_email or os.getenv("CONTACT_EMAIL") or "anonymous@example.com"
        resolved_api_key = api_key or os.getenv("NCBI_API_KEY")
        if resolved_api_key:
            Entrez.api_key = resolved_api_key
        requests_per_sec = REQUESTS_PER_SEC_WITH_KEY if resolved_api_key else REQUESTS_PER_SEC_NO_KEY

        pmids, total_count = _search_pubmed(query, max_results)
        records = _fetch_records(pmids, requests_per_sec)
        results = _records_to_dataframe(records)

        resolved_output = output_csv or _default_output_path(query)
        output_path = _write_csv(results, resolved_output)

        urls_path: Optional[str] = None
        if save_urls_txt:
            urls = results["url"].dropna().tolist()
            resolved_urls_output = urls_output or resolved_output.rsplit(".", 1)[0] + "_urls.txt"
            urls_path = _write_text(urls, resolved_urls_output)

        # Publish the results into shared session state so downstream agents
        # (e.g. Research/RAG ingestion) can discover them without the path
        # being copied by hand, matching the ChEMBL/HIC toolkits.
        for state in update_state_targets(agent, session_state):
            state.setdefault("data_file_paths", {})
            state["data_file_paths"]["pubmed_results_path"] = output_path
            if urls_path:
                state["data_file_paths"]["pubmed_urls_path"] = urls_path
            register_session_object(
                state,
                "dataset",
                {
                    "dataset_path": output_path,
                    "urls_path": urls_path,
                    "query": query,
                    "total_count": total_count,
                    "fetched_count": int(len(results)),
                    "kind": "pubmed_literature",
                },
                label="PubMed literature results",
                source_agent="hic_data_agent",
                source_tool="search_pubmed_papers",
            )

        return {
            "file": output_path,
            "output_csv": output_path,
            "urls_output": urls_path,
            "query": query,
            "total_count": total_count,
            "fetched_count": int(len(results)),
            "duration_seconds": round(time.monotonic() - started_at, 3),
        }


def search_pubmed_papers(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return PubmedSearchToolkit().search_pubmed_papers(*args, **kwargs)
