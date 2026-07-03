"""MCP-safe PubMed literature search facade."""

from __future__ import annotations

import functools
from typing import Any, Optional

from .common import backend_unavailable


class PubmedSearchFacade:
    """Defer toolkit construction until a PubMed search call is made."""

    def __init__(self) -> None:
        self._inner: Any | None = None

    def _toolkit(self) -> Any:
        if self._inner is None:
            try:
                from cs_copilot.tools.databases.pubmed import PubmedSearchToolkit

                self._inner = PubmedSearchToolkit()
            except Exception as exc:  # noqa: BLE001
                raise backend_unavailable("PubMed search", exc) from exc
        return self._inner

    def search_pubmed_papers(
        self,
        query: Optional[str] = None,
        max_results: int = 200,
        output_csv: Optional[str] = None,
        save_urls_txt: bool = False,
        urls_output: Optional[str] = None,
        contact_email: Optional[str] = None,
        api_key: Optional[str] = None,
        agent: Any | None = None,
        session_state: dict[str, Any] | None = None,
    ) -> Any:
        """Search PubMed and fetch metadata for matching papers.

        Defaults to a VHH/nanobody hydrophobic-interaction-chromatography
        (HIC) literature query when ``query`` is omitted; pass an explicit
        PubMed E-utilities query for anything else.
        """
        toolkit = self._toolkit()
        kwargs: dict[str, Any] = {
            "max_results": max_results,
            "output_csv": output_csv,
            "save_urls_txt": save_urls_txt,
            "urls_output": urls_output,
            "contact_email": contact_email,
            "api_key": api_key,
            "agent": agent,
            "session_state": session_state,
        }
        if query is not None:
            kwargs["query"] = query
        return toolkit.search_pubmed_papers(**kwargs)


@functools.lru_cache(maxsize=1)
def pubmed_search_facade() -> PubmedSearchFacade:
    return PubmedSearchFacade()
