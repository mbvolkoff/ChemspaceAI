#!/usr/bin/env python
# coding: utf-8
"""Shared orchestration helpers for QSAR training toolkits.

This module intentionally keeps backend-specific training logic out of the
common layer. It centralizes the small, repeated orchestration pieces that all
training backends need: argument normalization, profile application, primary
artifact materialization, applicability-domain construction, plotting, summary
writing, and bundle file collection.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import pandas as pd
from scipy.stats import kendalltau, spearmanr

from cs_copilot.storage import S3

from .ad_builder import build_applicability_domain_from_training_data
from .backend import PredictionTaskSpec
from .qsar_plots import build_qsar_training_plots
from .qsar_training_policy import describe_compute_environment, resolve_training_profile

_ID_COLUMN_CANDIDATES = (
    "structure_id",
    "SeqID",
    "seq_id",
    "sequence_id",
    "id",
    "ID",
    "name",
    "Name",
    "smiles",
    "SMILES",
    "canonical_smiles",
    "smi",
    "structure",
)
_NON_FEATURE_METADATA_COLUMNS = frozenset(
    {
        "sequence",
        "Sequence",
        "seq",
        "Seq",
        "Drug_ID",
        "drug_id",
        "compound_id",
        "Compound_ID",
    }
)


def strip_unnamed_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy without CSV index columns such as ``Unnamed: 0``."""
    return df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")].copy()


def read_csv_storage_aware(path: str, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV from an explicit S3/file path, local path, or session storage path."""
    raw_path = str(path)
    if not raw_path.startswith(("s3://", "file://")):
        local_path = Path(raw_path).expanduser()
        if local_path.exists():
            return pd.read_csv(local_path, **kwargs)
    with S3.open(raw_path, "r") as fh:
        return pd.read_csv(fh, **kwargs)


def resolve_training_output_dir(output_dir: str) -> Path:
    """Resolve backend output directories without mangling explicit S3 URIs."""
    raw_output_dir = str(output_dir)
    if not raw_output_dir.startswith("s3://"):
        return Path(raw_output_dir).expanduser().resolve()

    digest = hashlib.sha256(raw_output_dir.encode("utf-8")).hexdigest()[:12]
    last_part = raw_output_dir.rstrip("/").rsplit("/", 1)[-1] or "training_output"
    safe_name = "".join(
        character if character.isalnum() or character in {"-", "_", "."} else "_"
        for character in last_part
    ).strip("._-")
    safe_name = safe_name or "training_output"
    return (
        Path(".files")
        / "prediction_outputs"
        / "s3_requested"
        / f"{safe_name}_{digest}"
    ).resolve()


def has_smiles_signal_in_frame(frame: pd.DataFrame, column: str) -> bool:
    """Return True when ``column`` holds at least one parseable SMILES value."""
    if not column or column not in frame.columns:
        return False
    values = [
        str(value) for value in frame[column].dropna().tolist() if str(value).strip()
    ]
    if not values:
        return False
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return any(Chem.MolFromSmiles(value) is not None for value in values)


def has_smiles_signal(train_csv: str, column: str, sample_size: int = 64) -> bool:
    """Return True when ``column`` in ``train_csv`` holds parseable SMILES."""
    if not column:
        return False
    try:
        frame = strip_unnamed_columns(read_csv_storage_aware(train_csv, nrows=sample_size))
    except Exception:
        return True
    return has_smiles_signal_in_frame(frame, column)


def resolve_dataset_id_column(df: pd.DataFrame, requested_column: str = "smiles") -> str:
    """Resolve a row identifier column for tabular QSAR datasets."""
    columns = list(df.columns)
    if requested_column in columns:
        return requested_column

    requested_lower = str(requested_column).lower()
    by_lower = {str(column).lower(): str(column) for column in columns}
    if requested_lower in by_lower:
        return by_lower[requested_lower]

    for candidate in _ID_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate
        candidate_lower = candidate.lower()
        if candidate_lower in by_lower:
            return by_lower[candidate_lower]

    raise KeyError(
        f"Row id column '{requested_column}' not found. Available columns: {columns}"
    )


def resolve_tabular_dataset_context(
    train_csv: str,
    *,
    id_column: str = "smiles",
    skip_molecule_applicability_domain: Optional[bool] = None,
    sample_size: int = 64,
) -> Dict[str, Any]:
    """Resolve id column and whether molecule-only QSAR machinery applies."""
    frame = strip_unnamed_columns(read_csv_storage_aware(train_csv, nrows=sample_size))
    resolved_id_column = resolve_dataset_id_column(frame, id_column)
    has_signal = has_smiles_signal_in_frame(frame, resolved_id_column)
    if skip_molecule_applicability_domain is None:
        skip_molecule_applicability_domain = not has_signal
    return {
        "resolved_id_column": resolved_id_column,
        "has_smiles_signal": has_signal,
        "skip_molecule_applicability_domain": bool(skip_molecule_applicability_domain),
    }


def infer_precomputed_feature_columns(
    train_csv: str,
    *,
    id_column: str,
    target_columns: Sequence[str],
    row_id_column: str = "__qsar_row_id",
) -> List[str]:
    """Infer numeric feature columns from a precomputed tabular QSAR dataset."""
    frame = strip_unnamed_columns(read_csv_storage_aware(train_csv))
    resolved_id_column = resolve_dataset_id_column(frame, id_column)
    excluded = {resolved_id_column, row_id_column, *target_columns, *_NON_FEATURE_METADATA_COLUMNS}
    feature_columns = [
        str(column)
        for column in frame.columns
        if str(column) not in excluded
        and not str(column).startswith("Unnamed:")
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    return feature_columns


def skipped_applicability_domain_summary(*, reason: str) -> Dict[str, Any]:
    """Standard payload when fingerprint applicability domain is intentionally skipped."""
    return {
        "enabled": False,
        "skipped": True,
        "reason": reason,
    }


def normalize_json_list_argument(
    value: Optional[Sequence[Any] | str],
    *,
    argument_name: str,
    coerce_numbers: bool = False,
    allow_scalar: bool = True,
    allow_comma_separated: bool = True,
) -> Optional[List[Any]]:
    """Normalize a list-like tool argument.

    Agents often pass list arguments as real lists, JSON strings, scalar
    strings, or comma-separated strings. This helper accepts those safe forms
    and raises a clear error for unsupported shapes.
    """
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed: Any = json.loads(stripped)
        except json.JSONDecodeError:
            if allow_comma_separated and "," in stripped:
                items = [item.strip() for item in stripped.split(",") if item.strip()]
            elif allow_scalar:
                items = [stripped]
            else:
                raise ValueError(
                    f"{argument_name} must be a list or a JSON-encoded list."
                ) from None
        else:
            if isinstance(parsed, list):
                items = parsed
            elif allow_scalar and isinstance(parsed, (str, int, float, bool)):
                items = [parsed]
            else:
                raise ValueError(
                    f"{argument_name} must be a list, scalar string, or JSON-encoded list."
                )
    elif isinstance(value, Sequence):
        items = list(value)
    else:
        raise ValueError(f"{argument_name} must be a list, scalar string, or JSON-encoded list.")

    if coerce_numbers:
        return [float(item) for item in items]
    return items


TrainingDefaultsProvider = Callable[[str], Dict[str, Any]]
TrainingProfileLimiter = Callable[[str, Dict[str, Any], bool], Dict[str, Any]]


def apply_training_profile(
    extra_args: Optional[Mapping[str, Any]],
    *,
    defaults_for_profile: TrainingDefaultsProvider,
    limit_profile_args: Optional[TrainingProfileLimiter] = None,
    compute_environment: Optional[Dict[str, Any]] = None,
    protected_profiles: Iterable[str] = ("heavy_validation", "benchmark"),
) -> Dict[str, Any]:
    """Apply shared training-profile resolution around backend-specific defaults."""
    requested = dict(extra_args or {})
    requested_profile = requested.pop("training_profile", None)
    requested_validation_protocol = requested.pop("validation_protocol", None)
    allow_heavy_compute = bool(requested.pop("allow_heavy_compute", False))

    compute_env = compute_environment or describe_compute_environment()
    resolved = resolve_training_profile(compute_env)
    profile = requested_profile or resolved["profile"]

    if not allow_heavy_compute and profile in set(protected_profiles):
        profile = resolved["profile"]

    merged = {
        **defaults_for_profile(profile),
        **requested,
    }
    if limit_profile_args is not None:
        merged = limit_profile_args(profile, merged, allow_heavy_compute)

    return {
        "compute_environment": compute_env,
        "training_profile": profile,
        "profile_reason": resolved["reason"],
        "validation_protocol": requested_validation_protocol,
        "extra_args": merged,
    }


def materialize_primary_protocol_artifacts(
    *,
    root_output_dir: Path,
    primary_run: Mapping[str, Any],
    model_filename: str,
) -> Dict[str, Optional[str]]:
    """Copy primary-run artifacts to canonical root-level locations."""
    root_model_dir = root_output_dir / "model_0"
    root_model_dir.mkdir(parents=True, exist_ok=True)

    file_map = {
        primary_run.get("model_path")
        or primary_run.get("best_model_path"): root_model_dir / model_filename,
        primary_run.get("test_predictions_path"): root_model_dir / "test_predictions.csv",
        primary_run.get("config_path"): root_output_dir / "config.toml",
        primary_run.get("splits_path"): root_output_dir / "splits.json",
    }
    copied: Dict[str, Optional[str]] = {
        "best_model_path": None,
        "test_predictions_path": None,
        "config_path": None,
        "splits_path": None,
    }

    for source_raw, target_path in file_map.items():
        if not source_raw:
            continue
        source_path = Path(str(source_raw)).expanduser()
        if not source_path.exists():
            continue
        if source_path.resolve() != target_path.resolve():
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target_path)
        if target_path == root_model_dir / model_filename:
            copied["best_model_path"] = str(target_path)
        elif target_path.name == "test_predictions.csv":
            copied["test_predictions_path"] = str(target_path)
        elif target_path.name == "config.toml":
            copied["config_path"] = str(target_path)
        elif target_path.name == "splits.json":
            copied["splits_path"] = str(target_path)
    return copied


def compute_regression_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    *,
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute the standard QSAR regression metrics on aligned values."""
    actual_values = pd.to_numeric(y_true, errors="coerce")
    predicted_values = pd.to_numeric(y_pred, errors="coerce")
    valid_mask = actual_values.notna() & predicted_values.notna()
    if not valid_mask.any():
        return {}

    actual = actual_values[valid_mask].astype(float)
    predicted = predicted_values[valid_mask].astype(float)
    residuals = actual - predicted
    mse = float((residuals.pow(2)).mean())
    mae = float(residuals.abs().mean())
    rae_denom = float((actual - float(actual.mean())).abs().sum())
    rae_num = float(residuals.abs().sum())
    centered = actual - float(actual.mean())
    ss_tot = float((centered.pow(2)).sum())
    ss_res = float((residuals.pow(2)).sum())
    spearman = None
    kendall = None
    try:
        spearman_stat = spearmanr(actual.to_numpy(), predicted.to_numpy(), nan_policy="omit")
        spearman = float(spearman_stat.statistic) if spearman_stat.statistic is not None else None
    except Exception:
        pass
    try:
        kendall_stat = kendalltau(actual.to_numpy(), predicted.to_numpy(), nan_policy="omit")
        kendall = float(kendall_stat.statistic) if kendall_stat.statistic is not None else None
    except Exception:
        pass
    return {
        "mse": mse,
        "mae": mae,
        "rae": float(rae_num / rae_denom) if rae_denom > 0 else None,
        "rmse": float(math.sqrt(mse)),
        "r2": float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else None,
        "spearman": spearman,
        "kendall": kendall,
        "n": int(valid_mask.sum()),
        **({"target_column": target_column} if target_column else {}),
    }


def build_applicability_domain_for_training(
    *,
    train_csv: str,
    primary_run: Mapping[str, Any],
    primary_output_dir: Path,
    task: PredictionTaskSpec,
    model_id_hint: Optional[str] = None,
    skip_molecule_applicability_domain: bool = False,
) -> Dict[str, Any]:
    """Build the standard hybrid Morgan applicability domain from the train split."""
    splits_path = Path(str(primary_run.get("splits_path") or primary_output_dir / "splits.json"))
    if not splits_path.exists():
        return {}

    split_payload = json.loads(splits_path.read_text())
    if not split_payload or "train" not in split_payload[0]:
        return {}

    dataset = strip_unnamed_columns(read_csv_storage_aware(train_csv))
    train_indices = split_payload[0].get("train") or []
    smiles_column = task.smiles_columns[0] if task.smiles_columns else "smiles"

    if skip_molecule_applicability_domain:
        return skipped_applicability_domain_summary(
            reason=(
                "Applicability domain is molecule-only; skipped for a non-SMILES "
                "precomputed-feature dataset."
            )
        )
    if smiles_column not in dataset.columns:
        return skipped_applicability_domain_summary(
            reason=(
                f"Applicability domain skipped: row id column '{smiles_column}' "
                "was not found in the training dataset."
            )
        )
    if not has_smiles_signal_in_frame(dataset, smiles_column):
        return skipped_applicability_domain_summary(
            reason=(
                f"Applicability domain skipped: column '{smiles_column}' does not "
                "contain parseable SMILES."
            )
        )

    ad_output_dir = primary_output_dir / "applicability_domain"
    try:
        return build_applicability_domain_from_training_data(
            dataset=dataset,
            train_indices=train_indices,
            smiles_column=smiles_column,
            output_dir=str(ad_output_dir),
            model_id=model_id_hint or primary_output_dir.name,
        )
    except ValueError as exc:
        if "no valid training molecules" in str(exc).lower():
            return skipped_applicability_domain_summary(reason=str(exc))
        raise


def build_training_plots_if_possible(
    *,
    train_csv: str,
    split_results: List[Dict[str, Any]],
    primary_run: Dict[str, Any],
    root_artifacts: Mapping[str, Optional[str]],
    root_output_dir: Path,
    target_column: Optional[str],
) -> Dict[str, str]:
    """Build standard QSAR plots when the required split artifacts are present."""
    if (
        not target_column
        or not root_artifacts.get("splits_path")
        or not root_artifacts.get("test_predictions_path")
    ):
        return {}

    plots_output_dir = root_output_dir / "artifacts" / "plots"
    try:
        return build_qsar_training_plots(
            train_csv=train_csv,
            split_results=[
                {
                    **item,
                    "splits_path": (
                        root_artifacts["splits_path"]
                        if item is primary_run
                        else item.get("splits_path")
                    ),
                    "test_predictions_path": (
                        root_artifacts["test_predictions_path"]
                        if item is primary_run
                        else item.get("test_predictions_path")
                    ),
                }
                for item in split_results
            ],
            primary_run={
                **primary_run,
                "splits_path": root_artifacts.get("splits_path") or primary_run.get("splits_path"),
                "test_predictions_path": root_artifacts.get("test_predictions_path")
                or primary_run.get("test_predictions_path"),
            },
            output_dir=str(plots_output_dir),
            target_column=target_column,
        )
    except Exception:
        return {}


def _prediction_columns(frame: pd.DataFrame, target_column: str) -> tuple[Optional[str], Optional[str]]:
    true_candidates = ["y_true", f"{target_column}_true", target_column]
    pred_candidates = ["y_pred", f"{target_column}_prediction", "prediction", target_column]
    true_col = next((column for column in true_candidates if column in frame.columns), None)
    pred_col = next((column for column in pred_candidates if column in frame.columns and column != true_col), None)
    return true_col, pred_col


def build_cross_validation_artifacts(
    *,
    split_results: List[Dict[str, Any]],
    output_dir: Path,
    target_column: str,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for split_result in split_results:
        predictions_path = split_result.get("test_predictions_path")
        split_payload = split_result.get("split_payload") or []
        if not predictions_path or not split_payload:
            continue
        path = Path(str(predictions_path)).expanduser()
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        true_col, pred_col = _prediction_columns(frame, target_column)
        test_indices = [int(idx) for idx in ((split_payload[0] or {}).get("test") or [])]
        if not true_col or not pred_col or len(frame) != len(test_indices):
            continue
        metadata = (split_payload[0] or {}).get("metadata") or {}
        repeat_index = int(metadata.get("cv_repeat") or split_result.get("repeat_index") or 1)
        fold_index = int(metadata.get("cv_fold") or split_result.get("fold_index") or 1)
        for row_index, source_row_index in enumerate(test_indices):
            y_true = pd.to_numeric(pd.Series([frame.iloc[row_index][true_col]]), errors="coerce").iloc[0]
            y_pred = pd.to_numeric(pd.Series([frame.iloc[row_index][pred_col]]), errors="coerce").iloc[0]
            if pd.isna(y_true) or pd.isna(y_pred):
                continue
            residual = float(y_true) - float(y_pred)
            rows.append(
                {
                    "repeat": repeat_index,
                    "fold": fold_index,
                    "fold_label": split_result.get("strategy_label"),
                    "source_row_index": source_row_index,
                    "y_true": float(y_true),
                    "y_pred": float(y_pred),
                    "residual": residual,
                    "absolute_error": abs(residual),
                }
            )

    if not rows:
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    fold_predictions = pd.DataFrame(rows)
    fold_predictions_path = output_dir / "cv_fold_predictions.csv"
    fold_predictions.to_csv(fold_predictions_path, index=False)

    repeat_rows: List[Dict[str, Any]] = []
    for repeat, group in fold_predictions.groupby("repeat", sort=True):
        metrics = compute_regression_metrics(
            group["y_true"],
            group["y_pred"],
            target_column=target_column,
        )
        metrics["repeat"] = int(repeat)
        metrics["q2"] = metrics.get("r2")
        repeat_rows.append(metrics)
    repeat_metrics = pd.DataFrame(repeat_rows)
    repeat_metrics_path = output_dir / "cv_repeat_metrics.csv"
    repeat_metrics.to_csv(repeat_metrics_path, index=False)

    metric_names = ("q2", "r2", "rmse", "mae", "mse", "rae", "spearman", "kendall")
    summary: Dict[str, Any] = {
        "n_repeats": int(fold_predictions["repeat"].nunique()),
        "n_folds": int(fold_predictions["fold"].nunique()),
        "n_predictions": int(len(fold_predictions)),
        "metrics": {},
    }
    for metric_name in metric_names:
        values = pd.to_numeric(repeat_metrics.get(metric_name), errors="coerce").dropna()
        if values.empty:
            continue
        summary["metrics"][metric_name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    mean_rmse = (summary["metrics"].get("rmse") or {}).get("mean")
    molecule_stats = (
        fold_predictions.groupby("source_row_index", as_index=False)
        .agg(y_true=("y_true", "first"), avg_pred=("y_pred", "mean"))
    )
    molecule_stats["abs_error"] = (molecule_stats["avg_pred"] - molecule_stats["y_true"]).abs()
    if mean_rmse is not None:
        molecule_stats["outlier"] = molecule_stats["abs_error"] >= (2.0 * float(mean_rmse))
        summary["outlier_threshold_abs_error"] = 2.0 * float(mean_rmse)
        summary["outlier_count"] = int(molecule_stats["outlier"].sum())
    molecule_stats_path = output_dir / "cv_molecule_stats.csv"
    molecule_stats.to_csv(molecule_stats_path, index=False)

    summary_path = output_dir / "cv_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return {
        "fold_predictions_path": str(fold_predictions_path),
        "repeat_metrics_path": str(repeat_metrics_path),
        "summary_path": str(summary_path),
        "molecule_stats_path": str(molecule_stats_path),
        "summary": summary,
    }


def write_training_summary(summary_path: Path, payload: Mapping[str, Any]) -> Path:
    """Write a canonical JSON training summary."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(dict(payload), indent=2) + "\n")
    return summary_path


def collect_training_bundle_files(
    *,
    train_csv: str,
    summary_path: Path,
    result: Mapping[str, Any],
    split_results: Iterable[Mapping[str, Any]],
    ad_summary: Mapping[str, Any],
    plot_artifacts: Mapping[str, str],
    curation_artifacts: Optional[Mapping[str, Any]] = None,
    activity_cliffs: Optional[Mapping[str, Any]] = None,
    extra_files: Optional[Iterable[Path]] = None,
) -> List[Path]:
    """Collect common training artifacts for a downloadable bundle."""
    files: List[Path] = [Path(train_csv).expanduser(), summary_path]
    for key in (
        "model_path",
        "best_model_path",
        "config_path",
        "splits_path",
        "test_predictions_path",
    ):
        if result.get(key):
            files.append(Path(str(result[key])).expanduser())
    for split_result in split_results:
        for key in (
            "summary_path",
            "model_path",
            "best_model_path",
            "test_predictions_path",
            "splits_path",
        ):
            if split_result.get(key):
                files.append(Path(str(split_result[key])).expanduser())
    for key in ("reference_store_path", "reference_manifest_path", "applicability_domain_path"):
        if ad_summary.get(key):
            files.append(Path(str(ad_summary[key])).expanduser())
    for artifact_path in plot_artifacts.values():
        files.append(Path(str(artifact_path)).expanduser())
    for artifact_path in ((curation_artifacts or {}).get("artifacts") or {}).values():
        if artifact_path:
            files.append(Path(str(artifact_path)).expanduser())
    curated_dataset_path = (curation_artifacts or {}).get("curated_dataset_path")
    if curated_dataset_path:
        files.append(Path(str(curated_dataset_path)).expanduser())

    cliffs = activity_cliffs or {}
    for key in ("annotated_training_csv", "summary_path", "clean_training_csv"):
        if cliffs.get(key):
            files.append(Path(str(cliffs[key])).expanduser())
    for variant in cliffs.get("variants") or []:
        if variant.get("filtered_training_csv"):
            files.append(Path(str(variant["filtered_training_csv"])).expanduser())
        training_result = variant.get("training_result") or {}
        for split_result in training_result.get("split_results") or []:
            for key in ("model_path", "best_model_path", "test_predictions_path", "splits_path"):
                if split_result.get(key):
                    files.append(Path(str(split_result[key])).expanduser())
    for artifact_path in (cliffs.get("plot_artifacts") or {}).values():
        files.append(Path(str(artifact_path)).expanduser())
    for artifact_path in (cliffs.get("loop_comparison_plot_artifacts") or {}).values():
        files.append(Path(str(artifact_path)).expanduser())
    if extra_files:
        files.extend(Path(path).expanduser() for path in extra_files)
    return files
