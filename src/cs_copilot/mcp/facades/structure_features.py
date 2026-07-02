"""MCP-safe structure feature (3D descriptor) facade."""

from __future__ import annotations

import functools
from typing import Any, List, Optional, Union

from .common import backend_unavailable


class StructureFeatureFacade:
    """Defer toolkit construction until a featurization call is made."""

    def __init__(self) -> None:
        self._inner: Any | None = None

    def _toolkit(self) -> Any:
        if self._inner is None:
            try:
                from cs_copilot.tools.structure.structure_feature_toolkit import (
                    StructureFeatureToolkit,
                )

                self._inner = StructureFeatureToolkit()
            except Exception as exc:  # noqa: BLE001
                raise backend_unavailable("Structure featurization", exc) from exc
        return self._inner

    def featurize_structures(
        self,
        structures: Union[str, List[str]],
        structure_ids: Optional[Union[str, List[str]]] = None,
        feature_prefix: str = "desc3d_",
        session_key: str = "structure_features",
        return_format: str = "summary",
    ) -> Any:
        """Compute 3D structural descriptors (SASA, shape, SSE, contacts, pLDDT).

        Accepts PDB artifact paths (as returned by ``predict_structures``),
        storage-relative paths, or raw PDB text. Saves a per-residue SASA CSV and
        a combined feature table (descriptor columns prefixed ``feature_prefix``,
        keyed on ``structure_id``, matching the small-molecule feature convention)
        as artifacts, and returns a compact summary or a per-structure list.
        """
        return self._toolkit().featurize_structures(
            structures=structures,
            structure_ids=structure_ids,
            feature_prefix=feature_prefix,
            session_key=session_key,
            return_format=return_format,
        )


@functools.lru_cache(maxsize=1)
def structure_feature_facade() -> StructureFeatureFacade:
    return StructureFeatureFacade()
