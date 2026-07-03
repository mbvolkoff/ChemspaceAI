"""MCP-safe online BLAST search facade."""

from __future__ import annotations

import functools
from typing import Any, Optional

from .common import backend_unavailable


class BlastSearchFacade:
    """Defer toolkit construction until a BLAST search call is made."""

    def __init__(self) -> None:
        self._inner: Any | None = None

    def _toolkit(self) -> Any:
        if self._inner is None:
            try:
                from cs_copilot.tools.structure.blast_search_toolkit import (
                    BlastSearchToolkit,
                )

                self._inner = BlastSearchToolkit()
            except Exception as exc:  # noqa: BLE001
                raise backend_unavailable("BLAST search", exc) from exc
        return self._inner

    def blast_search_sequences(
        self,
        input_csv: Optional[str] = None,
        id_column: Optional[str] = None,
        sequence_column: Optional[str] = None,
        output_csv: Optional[str] = None,
        program: str = "blastp",
        database: str = "nr",
        expect: float = 0.001,
        hitlist_size: int = 5,
        batch_size: int = 10,
        max_workers: int = 3,
        workdir: Optional[str] = None,
        max_sequences: Optional[int] = None,
        agent: Any | None = None,
        session_state: dict[str, Any] | None = None,
    ) -> Any:
        """Search an input CSV of sequences against NCBI public databases via BLAST.

        Runs each sequence through NCBI's online blastp/blastn service, caching
        raw XML per batch to a local workdir so re-running skips completed
        batches. Slow remote step; NCBI queueing can take minutes.
        """
        return self._toolkit().blast_search_sequences(
            input_csv=input_csv,
            id_column=id_column,
            sequence_column=sequence_column,
            output_csv=output_csv,
            program=program,
            database=database,
            expect=expect,
            hitlist_size=hitlist_size,
            batch_size=batch_size,
            max_workers=max_workers,
            workdir=workdir,
            max_sequences=max_sequences,
            agent=agent,
            session_state=session_state,
        )


@functools.lru_cache(maxsize=1)
def blast_search_facade() -> BlastSearchFacade:
    return BlastSearchFacade()
