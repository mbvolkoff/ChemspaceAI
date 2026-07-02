"""MCP-safe structure QSAR (sequence -> fold -> featurize -> train table) facade."""

from __future__ import annotations

import functools
from typing import Any, List, Optional, Union

from .common import backend_unavailable


class StructureQSARFacade:
    """Defer toolkit construction until a structure-QSAR prep call is made."""

    def __init__(self) -> None:
        self._inner: Any | None = None

    def _toolkit(self) -> Any:
        if self._inner is None:
            try:
                from cs_copilot.tools.structure.structure_qsar_toolkit import (
                    StructureQSARToolkit,
                )

                self._inner = StructureQSARToolkit()
            except Exception as exc:  # noqa: BLE001
                raise backend_unavailable("Structure QSAR preparation", exc) from exc
        return self._inner

    def curate_sequence_dataset(
        self,
        dataset_path: str,
        sequence_column: Optional[str] = None,
        target_columns: Optional[Union[str, List[str]]] = None,
        task_type: str = "regression",
        duplicate_conflict_threshold: float = 1.0,
        session_key: str = "structure_qsar_labels",
    ) -> Any:
        """Curate an uploaded (sequence, activity) CSV into a labels table.

        Validates/normalizes each protein sequence, deduplicates identical
        sequences (mean-aggregating regression targets within threshold), assigns
        a stable ``structure_id`` per unique sequence, and saves a
        ``[structure_id, sequence, *targets]`` labels CSV. Feed ``labels_csv``
        into ``prepare_structure_qsar_dataset``.
        """
        return self._toolkit().curate_sequence_dataset(
            dataset_path=dataset_path,
            sequence_column=sequence_column,
            target_columns=target_columns,
            task_type=task_type,
            duplicate_conflict_threshold=duplicate_conflict_threshold,
            session_key=session_key,
        )

    def prepare_structure_qsar_dataset(
        self,
        labels_csv: str,
        sequence_column: str = "sequence",
        target_columns: Optional[Union[str, List[str]]] = None,
        feature_prefix: str = "desc3d_",
        session_key: str = "structure_qsar_dataset",
    ) -> Any:
        """Fold + featurize a curated labels table into a training-ready QSAR CSV.

        Folds each sequence (AlphaFold DB / ESMFold), computes ``desc3d_`` 3D
        descriptors, and merges them onto the labels table on ``structure_id``.
        Returns ``train_csv`` + ``feature_columns`` + ``target_columns`` for
        ``train_qsar_model`` (LightGBM/TabICL, explicit ``feature_columns``,
        ``smiles_column="structure_id"``, random split).
        """
        return self._toolkit().prepare_structure_qsar_dataset(
            labels_csv=labels_csv,
            sequence_column=sequence_column,
            target_columns=target_columns,
            feature_prefix=feature_prefix,
            session_key=session_key,
        )

    def predict_sequences(
        self,
        sequences: Union[str, List[str]],
        feature_prefix: str = "desc3d_",
        session_key: str = "structure_qsar_inference",
    ) -> Any:
        """Fold + featurize raw sequences into a prediction-ready feature CSV.

        Inference counterpart of ``prepare_structure_qsar_dataset``: folds each
        sequence (AlphaFold DB / ESMFold), computes ``desc3d_`` 3D descriptors and
        writes a CSV keyed on ``structure_id``. Does not run the model; hand the
        returned ``inference_csv`` to ``predict_from_csv(model_id=..., input_csv=...,
        smiles_column="structure_id")``.
        """
        return self._toolkit().predict_sequences(
            sequences=sequences,
            feature_prefix=feature_prefix,
            session_key=session_key,
        )


@functools.lru_cache(maxsize=1)
def structure_qsar_facade() -> StructureQSARFacade:
    return StructureQSARFacade()
