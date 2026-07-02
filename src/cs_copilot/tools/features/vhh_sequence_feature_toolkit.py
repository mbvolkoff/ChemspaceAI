"""ChemSpace Copilot toolkit for VHH sequence featurization."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from agno.tools.toolkit import Toolkit

from cs_copilot.storage import S3

from .vhh_cdr import extract_abnumber_cdr_table, extract_biophi_compatible_cdr_table
from .vhh_cdr_features import cdr_physchem_features
from .vhh_isidaseq import build_isidaseq_features
from .vhh_matrix import build_sequence_feature_matrix
from .vhh_sequence import make_basic_feature_table


def _read_csv(path: str) -> pd.DataFrame:
    with S3.open(path, "r") as handle:
        return pd.read_csv(handle)


def _write_csv(df: pd.DataFrame, path: str) -> str:
    with S3.open(path, "w") as handle:
        df.to_csv(handle, index=False)
    return S3.path(path)


def _default_feature_path(input_csv: str, folder: str, suffix: str) -> str:
    stem = Path(str(input_csv)).stem or "vhh"
    return f"features/vhh/{folder}/{stem}{suffix}"


def _default_named_path(folder: str, name: str) -> str:
    return f"features/vhh/{folder}/{name}"


def _as_local_output_dir(output_dir: Optional[str]) -> Path:
    resolved = output_dir or S3.path("features/vhh/isidaseq")
    if str(resolved).startswith("s3://"):
        raise ValueError(
            "ISIDASeq writes multiple local sidecar files and cannot write directly to S3. "
            "Provide a local output_dir."
        )
    return Path(resolved).expanduser().resolve()


class VHHSequenceFeatureToolkit(Toolkit):
    """Tools for VHH sequence-only descriptors and CDR-aware feature matrices."""

    def __init__(self):
        super().__init__("vhh_sequence_features")
        self.register(self.vhh_basic_sequence_features)
        self.register(self.vhh_extract_abnumber_cdrs)
        self.register(self.vhh_extract_biophi_cdrs)
        self.register(self.vhh_cdr_physchem_features)
        self.register(self.vhh_isidaseq_features)
        self.register(self.vhh_build_sequence_feature_matrix)

    def vhh_basic_sequence_features(
        self,
        input_csv: str,
        output_csv: Optional[str] = None,
        id_column: Optional[str] = None,
        sequence_column: Optional[str] = None,
        metadata_columns: Optional[List[str]] = None,
        max_sequences: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compute whole-sequence physicochemical features for VHH/heavy sequences."""

        started_at = time.monotonic()
        df = _read_csv(input_csv)
        features = make_basic_feature_table(
            df,
            id_column=id_column,
            sequence_column=sequence_column,
            metadata_columns=metadata_columns,
            max_sequences=max_sequences,
        )
        resolved_output = output_csv or _default_feature_path(
            input_csv, "basic", "_basic_sequence_features.csv"
        )
        output_path = _write_csv(features, resolved_output)
        return {
            "output_csv": output_path,
            "rows_in": int(len(df)),
            "rows_out": int(len(features)),
            "columns_out": int(len(features.columns)),
            "num_numeric_features": int(
                len(
                    [
                        col
                        for col in features.columns
                        if col not in {"sequence_id", "sequence", "invalid_aa_set"}
                    ]
                )
            ),
            "duration_seconds": round(time.monotonic() - started_at, 3),
        }

    def vhh_extract_abnumber_cdrs(
        self,
        input_csv: str,
        output_long_csv: Optional[str] = None,
        output_wide_csv: Optional[str] = None,
        id_column: Optional[str] = None,
        sequence_column: Optional[str] = None,
        numbering_scheme: str = "imgt",
        abnumber_path: Optional[str] = None,
        max_sequences: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Extract AbNumber CDR1/CDR2/CDR3 tables for VHH/heavy sequences."""

        started_at = time.monotonic()
        df = _read_csv(input_csv)
        long_df, wide_df, error_df = extract_abnumber_cdr_table(
            df,
            id_column=id_column,
            sequence_column=sequence_column,
            numbering_scheme=numbering_scheme,
            abnumber_path=abnumber_path,
            max_sequences=max_sequences,
        )
        output_long_csv = output_long_csv or _default_named_path(
            "cdr_abnumber", "vhh_abnumber_cdrs_long.csv"
        )
        output_wide_csv = output_wide_csv or _default_named_path(
            "cdr_abnumber", "vhh_abnumber_cdrs_wide.csv"
        )
        long_path = _write_csv(long_df, output_long_csv)
        wide_path = _write_csv(wide_df, output_wide_csv)
        return {
            "output_long_csv": long_path,
            "output_wide_csv": wide_path,
            "rows_in": int(len(df)),
            "long_rows": int(len(long_df)),
            "wide_rows": int(len(wide_df)),
            "errors": int(len(error_df)),
            "error_preview": error_df.head(5).to_dict(orient="records"),
            "duration_seconds": round(time.monotonic() - started_at, 3),
        }

    def vhh_extract_biophi_cdrs(
        self,
        input_csv: str,
        output_long_csv: Optional[str] = None,
        output_wide_csv: Optional[str] = None,
        id_column: Optional[str] = None,
        sequence_column: Optional[str] = None,
        abnumber_path: Optional[str] = None,
        max_sequences: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Extract BioPhi-compatible CDR tables using AbNumber configurations."""

        started_at = time.monotonic()
        df = _read_csv(input_csv)
        long_df, wide_df, error_df = extract_biophi_compatible_cdr_table(
            df,
            id_column=id_column,
            sequence_column=sequence_column,
            abnumber_path=abnumber_path,
            max_sequences=max_sequences,
        )
        output_long_csv = output_long_csv or _default_named_path(
            "cdr_biophi", "vhh_biophi_cdrs_long.csv"
        )
        output_wide_csv = output_wide_csv or _default_named_path(
            "cdr_biophi", "vhh_biophi_cdrs_wide.csv"
        )
        long_path = _write_csv(long_df, output_long_csv)
        wide_path = _write_csv(wide_df, output_wide_csv)
        return {
            "output_long_csv": long_path,
            "output_wide_csv": wide_path,
            "rows_in": int(len(df)),
            "long_rows": int(len(long_df)),
            "wide_rows": int(len(wide_df)),
            "errors": int(len(error_df)),
            "error_preview": error_df.head(5).to_dict(orient="records"),
            "duration_seconds": round(time.monotonic() - started_at, 3),
        }

    def vhh_cdr_physchem_features(
        self,
        cdr_wide_csv: str,
        output_csv: Optional[str] = None,
        cdr_source: str = "auto",
    ) -> Dict[str, Any]:
        """Compute physicochemical descriptors from CDR wide tables."""

        started_at = time.monotonic()
        cdr_wide_df = _read_csv(cdr_wide_csv)
        feature_df = cdr_physchem_features(cdr_wide_df, cdr_source=cdr_source)
        output_csv = output_csv or _default_named_path(
            "cdr_physchem", "vhh_cdr_physchem_features.csv"
        )
        output_path = _write_csv(feature_df, output_csv)
        return {
            "output_csv": output_path,
            "rows_in": int(len(cdr_wide_df)),
            "rows_out": int(len(feature_df)),
            "columns_out": int(len(feature_df.columns)),
            "cdr_source": cdr_source,
            "duration_seconds": round(time.monotonic() - started_at, 3),
        }

    def vhh_isidaseq_features(
        self,
        input_csv: str,
        output_dir: Optional[str] = None,
        output_csv: Optional[str] = None,
        cdr_wide_csv: Optional[str] = None,
        isidaseq_script: Optional[str] = None,
        id_column: Optional[str] = None,
        sequence_column: Optional[str] = None,
        max_sequences: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate ISIDASeq descriptors for one sequence table."""

        started_at = time.monotonic()
        result = build_isidaseq_features(
            input_csv,
            output_dir=_as_local_output_dir(output_dir),
            output_csv=output_csv,
            cdr_wide_csv=cdr_wide_csv,
            isidaseq_script=isidaseq_script,
            id_column=id_column,
            sequence_column=sequence_column,
            max_sequences=max_sequences,
        )
        result["duration_seconds"] = round(time.monotonic() - started_at, 3)
        return result

    def vhh_build_sequence_feature_matrix(
        self,
        base_csv: str,
        feature_csvs: List[str],
        output_csv: Optional[str] = None,
        join_on: Optional[List[str]] = None,
        base_columns_to_keep: Optional[List[str]] = None,
        drop_duplicate_feature_columns: bool = True,
    ) -> Dict[str, Any]:
        """Join precomputed VHH sequence feature tables into one strict matrix."""

        started_at = time.monotonic()
        if not feature_csvs:
            raise ValueError("feature_csvs must contain at least one feature table.")
        base_df = _read_csv(base_csv)
        feature_dfs = [_read_csv(path) for path in feature_csvs]
        matrix = build_sequence_feature_matrix(
            base_df,
            feature_dfs,
            join_on=join_on,
            base_columns_to_keep=base_columns_to_keep,
            drop_duplicate_feature_columns=drop_duplicate_feature_columns,
        )
        output_csv = output_csv or _default_feature_path(base_csv, "sequence_matrix", "_matrix.csv")
        output_path = _write_csv(matrix, output_csv)
        return {
            "output_csv": output_path,
            "rows_in_base": int(len(base_df)),
            "rows_out": int(len(matrix)),
            "feature_tables": int(len(feature_dfs)),
            "columns_out": int(len(matrix.columns)),
            "join_on": join_on or ["sequence_id"],
            "duration_seconds": round(time.monotonic() - started_at, 3),
        }


def vhh_basic_sequence_features(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return VHHSequenceFeatureToolkit().vhh_basic_sequence_features(*args, **kwargs)


def vhh_extract_abnumber_cdrs(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return VHHSequenceFeatureToolkit().vhh_extract_abnumber_cdrs(*args, **kwargs)


def vhh_extract_biophi_cdrs(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return VHHSequenceFeatureToolkit().vhh_extract_biophi_cdrs(*args, **kwargs)


def vhh_cdr_physchem_features(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return VHHSequenceFeatureToolkit().vhh_cdr_physchem_features(*args, **kwargs)


def vhh_isidaseq_features(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return VHHSequenceFeatureToolkit().vhh_isidaseq_features(*args, **kwargs)


def vhh_build_sequence_feature_matrix(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return VHHSequenceFeatureToolkit().vhh_build_sequence_feature_matrix(*args, **kwargs)
