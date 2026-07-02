#!/usr/bin/env python
# coding: utf-8
"""
Structure QSAR toolkit: protein sequences + activity -> ML-ready training table.

This is the bioinformatics *prep* layer that lets QSARIA train a QSAR model on
protein sequences the same way it trains on small molecules. It orchestrates the
two structure toolkits and the molecular feature merge, producing exactly the
input the tabular QSAR backends already consume:

1. ``curate_sequence_dataset`` -- takes an uploaded CSV of ``(sequence, activity)``
   rows, validates/normalizes each sequence, deduplicates identical sequences
   (mean-aggregating regression targets when their spread is within threshold,
   dropping conflicting groups), assigns a stable ``structure_id`` per unique
   sequence, and writes a compact labels table ``[structure_id, sequence,
   *targets]``.
2. ``prepare_structure_qsar_dataset`` -- folds each sequence to a 3D structure
   (``StructurePredictionToolkit``), computes ``desc3d_`` descriptors
   (``StructureFeatureToolkit``), and merges them onto the labels table on
   ``structure_id`` (``MolecularFeatureToolkit.build_tabular_qsar_dataset``),
   returning a training-ready wide CSV plus the ``feature_columns`` list.

The returned contract (``train_csv`` + ``feature_columns`` + ``target_columns`` +
``id_column``) plugs straight into
``QSARTrainingToolkit.train_qsar_model(..., backend_name="lightgbm"|"tabicl",
feature_columns=...)`` which takes its precomputed-features path (no SMILES
featurization). Scaffold/cluster splits, activity cliffs, consensus ensembles and
fingerprint applicability domain are molecule-only and do not apply here; use a
random split and LightGBM/TabICL only.

Folding is the slow, remote step (ESMFold); this toolkit is exposed as a
long-running MCP worker tool.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from agno.agent import Agent
from agno.tools.toolkit import Toolkit

from cs_copilot.storage import S3, OutputOperation, operation_rel_path
from cs_copilot.tools.io.session_memory import register_session_object, update_state_targets

from .structure_feature_toolkit import StructureFeatureToolkit
from .structure_prediction_toolkit import (
    SUPPORTED_AMINO_ACIDS,
    StructurePredictionToolkit,
    _normalize_protein_sequence,
)

logger = logging.getLogger(__name__)

QSAR_ARTIFACT_DIR = "qsar"
STRUCTURE_ID_COLUMN = "structure_id"
SEQUENCE_COLUMN = "sequence"
DEFAULT_FEATURE_PREFIX = "desc3d_"
DEFAULT_DUPLICATE_CONFLICT_THRESHOLD = 1.0

# Column-name candidates used to auto-detect the sequence column, mirroring the
# SMILES-column detection in DatasetCurationToolkit.identify_qsar_columns.
SEQUENCE_COLUMN_CANDIDATES = (
    "sequence",
    "Sequence",
    "seq",
    "fasta",
    "protein_sequence",
    "aa_sequence",
    "aa",
)
# Columns never treated as a regression/classification target when auto-detecting.
NON_TARGET_COLUMNS = frozenset(
    {STRUCTURE_ID_COLUMN, "id", "ID", "name", "Name", "index", "Unnamed: 0"}
)


class StructureQSARError(Exception):
    """Exception raised for structure-QSAR preparation errors."""

    pass


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def _load_dataset(dataset_path: str):
    """Load a CSV from a local path or storage path (mirrors curation helper)."""
    import pandas as pd

    path = Path(str(dataset_path)).expanduser()
    if path.exists():
        return pd.read_csv(path)
    with S3.open(dataset_path, "r") as fh:
        return pd.read_csv(fh)


def _save_table_artifact(
    filename: str,
    df,
    *,
    session_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Persist a DataFrame as a CSV artifact under the structure QSAR folder."""
    rel_path = operation_rel_path(
        OutputOperation.STRUCTURE_PREDICTION,
        QSAR_ARTIFACT_DIR,
        filename,
        session_state=session_state,
        workflow_slug="structure_prediction",
    )
    with S3.open(rel_path, "w") as handle:
        handle.write(df.to_csv(index=False))
    return {"artifact_path": S3.path(rel_path), "artifact_rel_path": rel_path}


# --------------------------------------------------------------------------- #
# Column identification + sequence normalization
# --------------------------------------------------------------------------- #
def _identify_sequence_column(columns: List[str], preferred: Optional[str]) -> Optional[str]:
    if preferred and preferred in columns:
        return preferred
    for candidate in SEQUENCE_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate
    return None


def _identify_target_columns(
    df,
    sequence_column: Optional[str],
    preferred_target_columns: Optional[List[str]],
) -> List[str]:
    import pandas as pd

    columns = list(df.columns)
    if preferred_target_columns:
        return [column for column in preferred_target_columns if column in columns]
    excluded = set(NON_TARGET_COLUMNS)
    if sequence_column:
        excluded.add(sequence_column)
    numeric_candidates = [
        column
        for column in columns
        if column not in excluded and pd.api.types.is_numeric_dtype(df[column])
    ]
    return numeric_candidates[:1]


def _coerce_target_columns(target_columns: Optional[Union[str, List[str]]]) -> List[str]:
    if target_columns is None:
        return []
    if isinstance(target_columns, str):
        return [target_columns]
    return [str(column) for column in target_columns]


# --------------------------------------------------------------------------- #
# Sequence dedup
# --------------------------------------------------------------------------- #
def _dedup_sequences(
    df,
    sequence_column: str,
    target_columns: List[str],
    task_type: str,
    conflict_threshold: float,
) -> Dict[str, Any]:
    """Collapse identical sequences into one row.

    Regression targets are mean-aggregated when their spread within a group stays
    within ``conflict_threshold``; conflicting groups are dropped. For
    non-regression tasks duplicate groups keep their first row. Mirrors the shape
    of ``DatasetCurationToolkit._resolve_regression_duplicates`` but keyed on the
    normalized sequence rather than a canonical SMILES.
    """
    import pandas as pd

    is_regression = str(task_type).strip().lower() == "regression"
    rows: List[Dict[str, Any]] = []
    groups_detected = 0
    groups_aggregated = 0
    conflicting_groups = 0
    conflicting_rows_removed = 0

    for _sequence, group in df.groupby(sequence_column, dropna=False, sort=False):
        if len(group) == 1:
            rows.append(group.iloc[0].to_dict())
            continue

        groups_detected += 1

        if not is_regression:
            rows.append(group.iloc[0].to_dict())
            groups_aggregated += 1
            continue

        is_conflicting = False
        for target in target_columns:
            series = pd.to_numeric(group[target], errors="coerce").dropna()
            if len(series) <= 1:
                continue
            if float(series.max() - series.min()) > conflict_threshold:
                is_conflicting = True
                break

        if is_conflicting:
            conflicting_groups += 1
            conflicting_rows_removed += int(len(group))
            continue

        aggregated = group.iloc[0].to_dict()
        for target in target_columns:
            aggregated[target] = float(pd.to_numeric(group[target], errors="coerce").mean())
        rows.append(aggregated)
        groups_aggregated += 1

    resolved = pd.DataFrame(rows, columns=df.columns) if rows else df.iloc[0:0].copy()
    return {
        "dataframe": resolved.reset_index(drop=True),
        "duplicate_groups_detected": groups_detected,
        "duplicate_groups_aggregated": groups_aggregated,
        "duplicate_conflicting_groups": conflicting_groups,
        "duplicate_conflicting_rows_removed": conflicting_rows_removed,
    }


class StructureQSARToolkit(Toolkit):
    """
    Prepare protein-sequence QSAR datasets: curate sequences, fold, featurize.

    Two-step bioinformatics prep for training a QSAR model on protein sequences:
    ``curate_sequence_dataset`` turns an uploaded ``(sequence, activity)`` CSV
    into a clean labels table keyed on ``structure_id``; then
    ``prepare_structure_qsar_dataset`` folds each sequence, computes ``desc3d_``
    3D descriptors, and merges them into a training-ready wide CSV with an
    explicit ``feature_columns`` list. Feed the result to
    ``QSARTrainingToolkit.train_qsar_model`` with ``backend_name="lightgbm"`` or
    ``"tabicl"``, an explicit ``feature_columns``, ``smiles_column="structure_id"``
    and a random split.
    """

    def __init__(self) -> None:
        super().__init__("structure_qsar")
        self.register(self.curate_sequence_dataset)
        self.register(self.prepare_structure_qsar_dataset)
        self.register(self.predict_sequences)

    # ------------------------------------------------------------------ #
    # Step 1: sequence curation
    # ------------------------------------------------------------------ #
    def curate_sequence_dataset(
        self,
        dataset_path: str,
        sequence_column: Optional[str] = None,
        target_columns: Optional[Union[str, List[str]]] = None,
        task_type: str = "regression",
        duplicate_conflict_threshold: float = DEFAULT_DUPLICATE_CONFLICT_THRESHOLD,
        session_key: str = "structure_qsar_labels",
        agent: Optional[Agent] = None,
        session_state: Optional[Dict[str, Any]] = None,
        _source_tool: str = "curate_sequence_dataset",
    ) -> Dict[str, Any]:
        """
        Curate an uploaded ``(sequence, activity)`` dataset into a labels table.

        Validates and normalizes each protein sequence, drops rows with an empty
        or non-amino-acid sequence, deduplicates identical sequences (mean-
        aggregating regression targets within ``duplicate_conflict_threshold``,
        dropping conflicting groups), assigns a stable ``structure_id`` per unique
        sequence, and writes a ``[structure_id, sequence, *targets]`` labels CSV
        artifact. This is the protein analogue of QSAR SMILES curation and the
        input to ``prepare_structure_qsar_dataset``.

        Args:
            dataset_path: Path to the uploaded CSV (local or storage path). Use the
                path from the session ``uploaded_files`` map.
            sequence_column: Name of the amino-acid sequence column; auto-detected
                (``sequence``/``seq``/``fasta``/...) when omitted.
            target_columns: Activity/label column(s); the first numeric non-id
                column is used when omitted.
            task_type: ``"regression"`` (default) or ``"classification"``. Only
                regression mean-aggregates duplicates.
            duplicate_conflict_threshold: Max within-group target spread tolerated
                before a duplicate sequence group is dropped as conflicting.
            session_key: Session-state key for the labels pointer.
            agent: Injected by the runtime; do not set manually.
            session_state: Injected by the runtime; do not set manually.

        Returns:
            A summary dict with ``labels_csv``, ``sequence_column`` (always
            ``"sequence"`` in the output), ``target_columns``, ``task_type``,
            row counts and dedup statistics.
        """
        import pandas as pd

        df = _load_dataset(dataset_path)
        rows_in = int(len(df))
        columns = list(df.columns)

        resolved_sequence_column = _identify_sequence_column(columns, sequence_column)
        if not resolved_sequence_column:
            raise StructureQSARError(
                "Could not find a sequence column. Provide sequence_column explicitly "
                f"(looked for {list(SEQUENCE_COLUMN_CANDIDATES)}; available: {columns})."
            )

        resolved_targets = _identify_target_columns(
            df, resolved_sequence_column, _coerce_target_columns(target_columns)
        )
        if not resolved_targets:
            raise StructureQSARError(
                "Could not identify a target/activity column. Provide target_columns "
                f"explicitly (available: {columns})."
            )
        missing_targets = [column for column in resolved_targets if column not in columns]
        if missing_targets:
            raise StructureQSARError(f"Target columns not found: {missing_targets}")

        working = df.copy()
        # Normalize sequences and flag invalid ones (empty / non-amino-acid).
        normalized: List[Optional[str]] = []
        invalid_reasons: List[Optional[str]] = []
        for raw in working[resolved_sequence_column].tolist():
            seq = _normalize_protein_sequence(raw if isinstance(raw, str) else str(raw))
            if not seq:
                normalized.append(None)
                invalid_reasons.append("empty_or_non_string")
                continue
            bad = sorted({residue for residue in seq if residue not in SUPPORTED_AMINO_ACIDS})
            if bad:
                normalized.append(None)
                invalid_reasons.append(f"unsupported_residues:{''.join(bad)}")
            else:
                normalized.append(seq)
                invalid_reasons.append(None)

        working[SEQUENCE_COLUMN] = normalized
        n_invalid = int(sum(1 for reason in invalid_reasons if reason is not None))
        working = working[working[SEQUENCE_COLUMN].notna()].copy()

        # Coerce targets to numeric and drop rows with missing target values.
        for target in resolved_targets:
            working[target] = pd.to_numeric(working[target], errors="coerce")
        n_missing_target = int(working[resolved_targets].isna().any(axis=1).sum())
        working = working.dropna(subset=resolved_targets).copy()

        # Keep only the columns we need before dedup, then collapse duplicates.
        labels = working[[SEQUENCE_COLUMN, *resolved_targets]].copy()
        dedup = _dedup_sequences(
            labels,
            SEQUENCE_COLUMN,
            resolved_targets,
            task_type,
            duplicate_conflict_threshold,
        )
        labels = dedup["dataframe"]

        if labels.empty:
            raise StructureQSARError(
                "No usable rows remain after sequence validation and deduplication."
            )

        # Assign a stable structure_id per unique sequence.
        labels.insert(
            0,
            STRUCTURE_ID_COLUMN,
            [f"seq_{i + 1:04d}" for i in range(len(labels))],
        )

        artifact = _save_table_artifact(
            "sequence_labels.csv", labels, session_state=_persist_state(agent, session_state)
        )

        rows_out = int(len(labels))
        summary = {
            "labels_csv": artifact["artifact_path"],
            "labels_rel_path": artifact["artifact_rel_path"],
            "sequence_column": SEQUENCE_COLUMN,
            "id_column": STRUCTURE_ID_COLUMN,
            "target_columns": resolved_targets,
            "task_type": task_type,
            "rows_in": rows_in,
            "rows_out": rows_out,
            "invalid_sequences_dropped": n_invalid,
            "missing_target_rows_dropped": n_missing_target,
            "duplicate_groups_detected": dedup["duplicate_groups_detected"],
            "duplicate_groups_aggregated": dedup["duplicate_groups_aggregated"],
            "duplicate_conflicting_groups": dedup["duplicate_conflicting_groups"],
            "duplicate_conflicting_rows_removed": dedup["duplicate_conflicting_rows_removed"],
            "note": (
                f"Curated {rows_out} unique sequences from {rows_in} rows. Labels table "
                "saved as a CSV artifact keyed on structure_id. Pass labels_csv to "
                "prepare_structure_qsar_dataset to fold + featurize into a training set."
            ),
        }

        for state in update_state_targets(agent, session_state):
            state[session_key] = {
                "labels_csv": artifact["artifact_path"],
                "target_columns": resolved_targets,
                "task_type": task_type,
                "rows_out": rows_out,
            }
        return summary

    # ------------------------------------------------------------------ #
    # Step 2: fold + featurize + merge -> training-ready table
    # ------------------------------------------------------------------ #
    def prepare_structure_qsar_dataset(
        self,
        labels_csv: str,
        sequence_column: str = SEQUENCE_COLUMN,
        target_columns: Optional[Union[str, List[str]]] = None,
        feature_prefix: str = DEFAULT_FEATURE_PREFIX,
        session_key: str = "structure_qsar_dataset",
        agent: Optional[Agent] = None,
        session_state: Optional[Dict[str, Any]] = None,
        _source_tool: str = "prepare_structure_qsar_dataset",
    ) -> Dict[str, Any]:
        """
        Fold + featurize a curated labels table into a training-ready QSAR CSV.

        For each row, folds the sequence to a 3D structure (AlphaFold DB / ESMFold),
        computes ``desc3d_`` 3D descriptors, and merges them onto the labels table
        on ``structure_id``. Sequences that fail folding or featurization are
        dropped (reported in ``n_failed``) rather than aborting the batch.

        The returned ``train_csv`` + ``feature_columns`` + ``target_columns`` plug
        directly into ``train_qsar_model(train_csv=..., backend_name="lightgbm"|
        "tabicl", feature_columns=..., target_columns=..., smiles_column=
        "structure_id", validation_strategy={"split_family": "random", ...})``.
        Only the tabular backends apply -- Chemprop, scaffold/cluster splits,
        activity cliffs and ensembles are molecule-only.

        Args:
            labels_csv: Path to the labels CSV from ``curate_sequence_dataset``
                (``structure_id`` + sequence + target columns).
            sequence_column: Name of the sequence column in ``labels_csv``.
            target_columns: Target column(s); inferred from numeric label columns
                when omitted.
            feature_prefix: Prefix for the 3D descriptor columns (default
                ``desc3d_``), matching the small-molecule feature convention.
            session_key: Session-state key for the dataset pointer.
            agent: Injected by the runtime; do not set manually.
            session_state: Injected by the runtime; do not set manually.

        Returns:
            A dict with ``train_csv``, ``feature_columns``, ``target_columns``,
            ``id_column`` (``"structure_id"``), ``task_type_hint``, ``n_structures``,
            ``n_failed`` and artifact pointers.
        """
        import pandas as pd

        started_at = time.monotonic()
        labels = _load_dataset(labels_csv)
        if STRUCTURE_ID_COLUMN not in labels.columns:
            raise StructureQSARError(
                f"labels_csv must contain a '{STRUCTURE_ID_COLUMN}' column "
                "(produced by curate_sequence_dataset)."
            )
        if sequence_column not in labels.columns:
            raise StructureQSARError(
                f"labels_csv is missing the sequence column '{sequence_column}'."
            )

        resolved_targets = _coerce_target_columns(target_columns) or [
            column
            for column in labels.columns
            if column not in (STRUCTURE_ID_COLUMN, sequence_column)
            and pd.api.types.is_numeric_dtype(labels[column])
        ]
        if not resolved_targets:
            raise StructureQSARError(
                "No target columns found in labels_csv; pass target_columns explicitly."
            )

        structure_ids = [str(value) for value in labels[STRUCTURE_ID_COLUMN].tolist()]
        sequences = [str(value) for value in labels[sequence_column].tolist()]
        n_input = len(structure_ids)

        persist = _persist_state(agent, session_state)

        # 1) Fold every sequence (index-aligned to the labels rows).
        prediction_toolkit = StructurePredictionToolkit()
        predictions = prediction_toolkit.predict_structures(
            sequences=sequences,
            return_format="list",
            agent=agent,
            session_state=session_state,
        )

        folded: List[Dict[str, str]] = []  # {structure_id, rel_path}
        fold_failures: List[Dict[str, Any]] = []
        for structure_id, prediction in zip(structure_ids, predictions, strict=False):
            if prediction.get("valid") and prediction.get("artifact_rel_path"):
                folded.append(
                    {
                        "structure_id": structure_id,
                        "rel_path": prediction["artifact_rel_path"],
                    }
                )
            else:
                fold_failures.append(
                    {
                        "structure_id": structure_id,
                        "stage": "fold",
                        "error": prediction.get("error"),
                    }
                )

        if not folded:
            raise StructureQSARError(
                "No sequences could be folded; cannot build a training dataset. "
                f"First error: {fold_failures[0]['error'] if fold_failures else 'unknown'}."
            )

        # 2) Featurize the folded structures into a desc3d_ table.
        feature_toolkit = StructureFeatureToolkit()
        feature_summary = feature_toolkit.featurize_structures(
            structures=[item["rel_path"] for item in folded],
            structure_ids=[item["structure_id"] for item in folded],
            feature_prefix=feature_prefix,
            return_format="summary",
            agent=agent,
            session_state=session_state,
        )
        features_table_path = feature_summary.get("features_table_path")
        if not features_table_path:
            raise StructureQSARError(
                "Featurization produced no combined feature table; "
                "check that freesasa and biotite are installed (uv sync)."
            )

        feature_df = _load_dataset(features_table_path)
        if STRUCTURE_ID_COLUMN not in feature_df.columns:
            raise StructureQSARError("Feature table is missing the structure_id column.")
        valid_ids = [str(value) for value in feature_df[STRUCTURE_ID_COLUMN].tolist()]
        feature_columns = [column for column in feature_df.columns if column != STRUCTURE_ID_COLUMN]

        # 3) Restrict the labels base to successfully-featurized structures, then
        #    reuse build_tabular_qsar_dataset for a strict 1:1 join on structure_id.
        base = labels[labels[STRUCTURE_ID_COLUMN].astype(str).isin(set(valid_ids))].copy()
        base_columns = [STRUCTURE_ID_COLUMN, sequence_column, *resolved_targets]
        base = base[[column for column in base_columns if column in base.columns]]
        base_artifact = _save_table_artifact(
            "sequence_labels_folded.csv", base, session_state=persist
        )

        from cs_copilot.tools.features.molecular_feature_toolkit import MolecularFeatureToolkit

        merge = MolecularFeatureToolkit().build_tabular_qsar_dataset(
            base_csv=base_artifact["artifact_rel_path"],
            feature_csvs=[features_table_path],
            join_on=[STRUCTURE_ID_COLUMN],
            canonicalize_smiles_join=False,
        )
        train_csv = merge["output_csv"]

        n_structures = len(valid_ids)
        n_failed = n_input - n_structures
        feature_failures = [
            {"structure_id": item["structure_id"], "stage": "featurize"}
            for item in folded
            if str(item["structure_id"]) not in set(valid_ids)
        ]

        result = {
            "train_csv": train_csv,
            "feature_columns": feature_columns,
            "target_columns": resolved_targets,
            "id_column": STRUCTURE_ID_COLUMN,
            "smiles_column": STRUCTURE_ID_COLUMN,
            "feature_prefix": feature_prefix,
            "n_structures": n_structures,
            "n_failed": n_failed,
            "num_features": len(feature_columns),
            "labels_csv": base_artifact["artifact_path"],
            "features_table_path": features_table_path,
            "failures": (fold_failures + feature_failures)[:20],
            "recommended_backends": ["lightgbm", "tabicl"],
            "recommended_split_family": "random",
            "duration_seconds": round(time.monotonic() - started_at, 3),
            "note": (
                f"Built a training-ready table for {n_structures}/{n_input} sequences "
                f"({n_failed} failed). Train with train_qsar_model(train_csv, "
                "backend_name='lightgbm' or 'tabicl', feature_columns=<feature_columns>, "
                "target_columns=<target_columns>, smiles_column='structure_id', "
                "validation_strategy={'split_family':'random',...}). Scaffold/cluster "
                "splits, activity cliffs, ensembles and Chemprop do not apply to protein "
                "descriptors."
            ),
        }

        registered_id: Optional[str] = None
        for state in update_state_targets(agent, session_state):
            state[session_key] = {
                "train_csv": train_csv,
                "feature_columns": feature_columns,
                "target_columns": resolved_targets,
                "id_column": STRUCTURE_ID_COLUMN,
                "n_structures": n_structures,
            }
            registered_id = register_session_object(
                state,
                "dataset",
                {
                    "dataset_type": "structure_qsar",
                    "session_key": session_key,
                    "train_csv": train_csv,
                    "feature_columns": feature_columns,
                    "target_columns": resolved_targets,
                    "id_column": STRUCTURE_ID_COLUMN,
                    "n_structures": n_structures,
                    "n_failed": n_failed,
                },
                label=f"Structure QSAR dataset ({n_structures}/{n_input})",
                source_agent=getattr(agent, "name", None),
                source_tool=_source_tool,
                set_current=True,
                current_role="dataset",
            )
        result["registered_dataset_id"] = registered_id
        return result

    # ------------------------------------------------------------------ #
    # Inference prep: raw sequences -> fold + featurize -> prediction CSV
    # ------------------------------------------------------------------ #
    def predict_sequences(
        self,
        sequences: Union[str, List[str]],
        feature_prefix: str = DEFAULT_FEATURE_PREFIX,
        session_key: str = "structure_qsar_inference",
        agent: Optional[Agent] = None,
        session_state: Optional[Dict[str, Any]] = None,
        _source_tool: str = "predict_sequences",
    ) -> Dict[str, Any]:
        """
        Fold + featurize raw sequences into a prediction-ready feature CSV.

        This is the inference-side counterpart of ``prepare_structure_qsar_dataset``:
        it folds each input sequence (AlphaFold DB / ESMFold), computes the same
        ``desc3d_`` 3D descriptors, and writes a CSV keyed on ``structure_id`` with
        one descriptor column per feature -- exactly the input a trained structure
        QSAR model consumes. It does **not** run the model itself (the ML stack is
        owned by the prediction tools); hand the returned ``inference_csv`` to
        ``predict_from_csv(model_id=..., input_csv=<inference_csv>,
        smiles_column="structure_id")`` to obtain predictions.

        Args:
            sequences: A single amino-acid sequence or a list of sequences.
            feature_prefix: Prefix for the 3D descriptor columns (default
                ``desc3d_``); must match the prefix the target model was trained on.
            session_key: Session-state key for the inference-table pointer.
            agent: Injected by the runtime; do not set manually.
            session_state: Injected by the runtime; do not set manually.

        Returns:
            A dict with ``inference_csv``, ``id_column`` (``"structure_id"``),
            ``feature_columns``, ``sequence_map`` (structure_id -> sequence),
            ``n_structures``, ``n_failed`` and artifact pointers.
        """
        started_at = time.monotonic()
        seq_list = _coerce_sequences(sequences)
        if not seq_list:
            raise StructureQSARError("At least one sequence is required.")

        structure_ids = [f"seq_{index + 1:04d}" for index in range(len(seq_list))]
        sequence_map = dict(zip(structure_ids, seq_list, strict=False))
        n_input = len(seq_list)
        persist = _persist_state(agent, session_state)

        prediction_toolkit = StructurePredictionToolkit()
        predictions = prediction_toolkit.predict_structures(
            sequences=seq_list,
            return_format="list",
            agent=agent,
            session_state=session_state,
        )

        folded: List[Dict[str, str]] = []
        fold_failures: List[Dict[str, Any]] = []
        for structure_id, prediction in zip(structure_ids, predictions, strict=False):
            if prediction.get("valid") and prediction.get("artifact_rel_path"):
                folded.append(
                    {"structure_id": structure_id, "rel_path": prediction["artifact_rel_path"]}
                )
            else:
                fold_failures.append(
                    {
                        "structure_id": structure_id,
                        "stage": "fold",
                        "error": prediction.get("error"),
                    }
                )

        if not folded:
            raise StructureQSARError(
                "No sequences could be folded; cannot build a prediction table. "
                f"First error: {fold_failures[0]['error'] if fold_failures else 'unknown'}."
            )

        feature_toolkit = StructureFeatureToolkit()
        feature_summary = feature_toolkit.featurize_structures(
            structures=[item["rel_path"] for item in folded],
            structure_ids=[item["structure_id"] for item in folded],
            feature_prefix=feature_prefix,
            return_format="summary",
            agent=agent,
            session_state=session_state,
        )
        features_table_path = feature_summary.get("features_table_path")
        if not features_table_path:
            raise StructureQSARError(
                "Featurization produced no combined feature table; "
                "check that freesasa and biotite are installed (uv sync)."
            )

        feature_df = _load_dataset(features_table_path)
        if STRUCTURE_ID_COLUMN not in feature_df.columns:
            raise StructureQSARError("Feature table is missing the structure_id column.")
        valid_ids = [str(value) for value in feature_df[STRUCTURE_ID_COLUMN].tolist()]
        feature_columns = [column for column in feature_df.columns if column != STRUCTURE_ID_COLUMN]

        # Attach the source sequence next to the id for provenance, then persist.
        inference_df = feature_df.copy()
        inference_df.insert(
            1,
            SEQUENCE_COLUMN,
            [sequence_map.get(structure_id, "") for structure_id in valid_ids],
        )
        artifact = _save_table_artifact(
            "sequence_inference.csv", inference_df, session_state=persist
        )

        n_structures = len(valid_ids)
        n_failed = n_input - n_structures
        feature_failures = [
            {"structure_id": item["structure_id"], "stage": "featurize"}
            for item in folded
            if str(item["structure_id"]) not in set(valid_ids)
        ]

        result = {
            "inference_csv": artifact["artifact_path"],
            "inference_rel_path": artifact["artifact_rel_path"],
            "id_column": STRUCTURE_ID_COLUMN,
            "feature_columns": feature_columns,
            "feature_prefix": feature_prefix,
            "sequence_map": {sid: sequence_map.get(sid, "") for sid in valid_ids},
            "n_structures": n_structures,
            "n_failed": n_failed,
            "num_features": len(feature_columns),
            "features_table_path": features_table_path,
            "failures": (fold_failures + feature_failures)[:20],
            "duration_seconds": round(time.monotonic() - started_at, 3),
            "note": (
                f"Folded + featurized {n_structures}/{n_input} sequences into a "
                "prediction-ready table keyed on structure_id. Run predictions with "
                "predict_from_csv(model_id=<structure QSAR model>, input_csv="
                "<inference_csv>, smiles_column='structure_id'); the model consumes "
                "the desc3d_ columns directly (no SMILES needed)."
            ),
        }

        for state in update_state_targets(agent, session_state):
            state[session_key] = {
                "inference_csv": artifact["artifact_path"],
                "id_column": STRUCTURE_ID_COLUMN,
                "feature_columns": feature_columns,
                "n_structures": n_structures,
            }
        return result


def _coerce_sequences(sequences: Union[str, List[str]]) -> List[str]:
    """Normalize a single sequence or list of sequences into a clean list."""
    if sequences is None:
        return []
    if isinstance(sequences, str):
        candidates = [sequences]
    else:
        candidates = [str(item) for item in sequences]
    return [item.strip() for item in candidates if item and str(item).strip()]


def _persist_state(
    agent: Optional[Agent], session_state: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Return the first persistence target (or None) for artifact writes."""
    targets = update_state_targets(agent, session_state)
    return targets[0] if targets else None
