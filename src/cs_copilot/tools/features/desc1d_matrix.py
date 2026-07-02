"""Table assembly helpers for VHH sequence feature matrices."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd


def coerce_join_on(join_on: Sequence[str] | str | None) -> list[str]:
    if join_on is None:
        return ["sequence_id"]
    if isinstance(join_on, str):
        return [join_on]
    if not join_on:
        raise ValueError("join_on cannot be empty.")
    return [str(column) for column in join_on]


def build_sequence_feature_matrix(
    base_df: pd.DataFrame,
    feature_dfs: Sequence[pd.DataFrame],
    *,
    join_on: Sequence[str] | str | None = None,
    base_columns_to_keep: Sequence[str] | None = None,
    drop_duplicate_feature_columns: bool = True,
) -> pd.DataFrame:
    """Strictly join precomputed sequence feature tables into one matrix."""

    join_columns = coerce_join_on(join_on)
    _validate_join_columns(base_df, join_columns, df_name="base_df")
    _validate_unique_keys(base_df, join_columns, df_name="base_df")

    if base_columns_to_keep is not None:
        base_columns = list(base_columns_to_keep)
        missing = [column for column in base_columns if column not in base_df.columns]
        if missing:
            raise ValueError(f"base_df is missing requested base columns: {missing}")
        matrix = base_df[base_columns].copy()
    else:
        matrix = base_df.copy()

    for index, feature_df in enumerate(feature_dfs, start=1):
        source_name = f"feature_dfs[{index}]"
        _validate_join_columns(feature_df, join_columns, df_name=source_name)
        _validate_unique_keys(feature_df, join_columns, df_name=source_name)
        non_join_columns = [column for column in feature_df.columns if column not in join_columns]
        colliding = [column for column in non_join_columns if column in matrix.columns]
        if colliding and drop_duplicate_feature_columns:
            non_join_columns = [column for column in non_join_columns if column not in colliding]
        elif colliding:
            raise ValueError(f"{source_name} has duplicate feature columns: {colliding}")
        if not non_join_columns:
            continue
        before_rows = len(matrix)
        matrix = matrix.merge(
            feature_df[join_columns + non_join_columns],
            on=join_columns,
            how="left",
            sort=False,
            validate="one_to_one",
        )
        if len(matrix) != before_rows:
            raise ValueError(f"{source_name} changed matrix row count during merge.")
        missing_rows = matrix[non_join_columns].isna().all(axis=1)
        if missing_rows.any():
            examples = matrix.loc[missing_rows, join_columns].head(5).to_dict(orient="records")
            raise ValueError(
                f"{source_name} did not match {int(missing_rows.sum())} base row(s). "
                f"Examples: {examples}"
            )
    return matrix


def build_sequence_feature_matrix_from_csvs(
    base_csv: str | Path,
    feature_csvs: Sequence[str | Path],
    *,
    output_csv: str | Path | None = None,
    join_on: Sequence[str] | str | None = None,
    base_columns_to_keep: Sequence[str] | None = None,
    drop_duplicate_feature_columns: bool = True,
) -> dict[str, object]:
    base_df = pd.read_csv(base_csv)
    feature_dfs = [pd.read_csv(path) for path in feature_csvs]
    matrix = build_sequence_feature_matrix(
        base_df,
        feature_dfs,
        join_on=join_on,
        base_columns_to_keep=base_columns_to_keep,
        drop_duplicate_feature_columns=drop_duplicate_feature_columns,
    )
    result: dict[str, object] = {
        "rows_out": int(len(matrix)),
        "columns_out": int(len(matrix.columns)),
        "feature_tables": len(feature_dfs),
        "join_on": coerce_join_on(join_on),
    }
    if output_csv is not None:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        matrix.to_csv(output_path, index=False)
        result["output_csv"] = str(output_path)
    return result


def _validate_join_columns(df: pd.DataFrame, join_on: list[str], *, df_name: str) -> None:
    missing = [column for column in join_on if column not in df.columns]
    if missing:
        raise ValueError(f"{df_name} is missing join columns: {missing}")


def _validate_unique_keys(df: pd.DataFrame, join_on: list[str], *, df_name: str) -> None:
    duplicates = df.duplicated(subset=join_on, keep=False)
    if duplicates.any():
        examples = df.loc[duplicates, join_on].head(5).to_dict(orient="records")
        raise ValueError(f"{df_name} has duplicate join keys {join_on}. Examples: {examples}")
