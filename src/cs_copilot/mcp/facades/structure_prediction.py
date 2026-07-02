"""MCP-safe structure prediction facade."""

from __future__ import annotations

import functools
from typing import Any, List, Optional, Union

from .common import backend_unavailable


class StructurePredictionFacade:
    """Defer toolkit construction until a structure prediction call is made."""

    def __init__(self) -> None:
        self._inner: Any | None = None

    def _toolkit(self) -> Any:
        if self._inner is None:
            try:
                from cs_copilot.tools.structure.structure_prediction_toolkit import (
                    StructurePredictionToolkit,
                )

                self._inner = StructurePredictionToolkit()
            except Exception as exc:  # noqa: BLE001
                raise backend_unavailable("Structure prediction", exc) from exc
        return self._inner

    def predict_structures(
        self,
        sequences: Union[str, List[str]],
        uniprot_accessions: Optional[Union[str, List[str]]] = None,
        prefer_alphafold_db: bool = True,
        session_key: str = "predicted_structures",
        return_format: str = "summary",
    ) -> Any:
        """Predict 3D structures for one or more protein sequences.

        Retrieves genuine AlphaFold structures from AlphaFold DB when a UniProt
        accession is supplied, otherwise folds de-novo with ESMFold. Persists a
        PDB artifact per structure and returns a compact summary or list.
        """
        return self._toolkit().predict_structures(
            sequences=sequences,
            uniprot_accessions=uniprot_accessions,
            prefer_alphafold_db=prefer_alphafold_db,
            session_key=session_key,
            return_format=return_format,
        )


@functools.lru_cache(maxsize=1)
def structure_prediction_facade() -> StructurePredictionFacade:
    return StructurePredictionFacade()
