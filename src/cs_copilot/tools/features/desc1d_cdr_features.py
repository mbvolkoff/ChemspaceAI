"""CDR-aware physicochemical features for VHH sequences."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from .desc1d_sequence import (
    AA_ORDER,
    AROMATIC,
    CHARGED,
    CDR_PATCH_WINDOWS,
    HIC_RESIDUE,
    HYDROPHOBIC,
    KYTE_DOOLITTLE,
    basic_sequence_features,
    count_in_set,
    longest_run,
    mean_scale,
    normalize_sequence,
    safe_divide,
    sliding_patch_features,
)


def cdr_region_physchem_features(
    sequence: object,
    *,
    patch_windows: Iterable[int] = CDR_PATCH_WINDOWS,
) -> dict[str, float | int | str]:
    """Compute compact CDR-region features for a single CDR sequence."""

    sequence = normalize_sequence(sequence, remove_gaps=True)
    n = len(sequence)
    hydrophobic_count = count_in_set(sequence, HYDROPHOBIC)
    aromatic_count = count_in_set(sequence, AROMATIC)
    charged_count = count_in_set(sequence, CHARGED)
    acidic_count = count_in_set(sequence, set("DE"))
    basic_count = count_in_set(sequence, set("KRH"))

    features: dict[str, float | int | str] = {
        "sequence": sequence,
        "length": n,
        "hydrophobic_count": hydrophobic_count,
        "hydrophobic_fraction": safe_divide(hydrophobic_count, n),
        "aromatic_count": aromatic_count,
        "aromatic_fraction": safe_divide(aromatic_count, n),
        "charged_count": charged_count,
        "charged_fraction": safe_divide(charged_count, n),
        "net_charge_proxy": basic_count - acidic_count,
        "net_charge_density_proxy": safe_divide(basic_count - acidic_count, n),
        "gravy_kd": mean_scale(sequence, KYTE_DOOLITTLE),
        "hic_residue_mean": mean_scale(sequence, HIC_RESIDUE),
        "longest_hydrophobic_run": longest_run(sequence, HYDROPHOBIC),
        "longest_aromatic_run": longest_run(sequence, AROMATIC),
    }
    for aa in AA_ORDER:
        features[f"aa_count_{aa}"] = sequence.count(aa)
        features[f"aa_frac_{aa}"] = safe_divide(sequence.count(aa), n)
    for window in patch_windows:
        features.update(sliding_patch_features(sequence, int(window), HIC_RESIDUE, "hic_patch"))
    return features


def prefixed_cdr_features(sequence: object, prefix: str) -> dict[str, float | int | str]:
    return {
        f"{prefix}_{key}": value
        for key, value in cdr_region_physchem_features(sequence).items()
    }


def abnumber_cdr_physchem_features(cdr_wide_df: pd.DataFrame) -> pd.DataFrame:
    """Build one-row-per-sequence CDR features from AbNumber wide CDR output."""

    rows: list[dict[str, object]] = []
    definition_labels = sorted(
        {
            column.split("_", 1)[0]
            for column in cdr_wide_df.columns
            if column.endswith("_cdr1") or column.endswith("_cdr2") or column.endswith("_cdr3")
        }
    )
    for record in cdr_wide_df.to_dict(orient="records"):
        row: dict[str, object] = {"sequence_id": str(record["sequence_id"])}
        if "sequence" in record:
            row["sequence"] = record["sequence"]
        for label in definition_labels:
            for region in ("cdr1", "cdr2", "cdr3"):
                column = f"{label}_{region}"
                if column not in record:
                    continue
                row.update(prefixed_cdr_features(record[column], f"{label}_{region}"))
        _add_combined_cdr_features(row, label_prefixes=definition_labels)
        rows.append(row)
    return pd.DataFrame(rows)


def biophi_cdr_physchem_features(cdr_wide_df: pd.DataFrame) -> pd.DataFrame:
    """Build one-row-per-sequence CDR features from BioPhi-compatible wide output."""

    if "cdr_label" not in cdr_wide_df.columns:
        return _biophi_one_row_wide_physchem_features(cdr_wide_df)

    # Backward-compatible path for the older shape with one row per sequence
    # and CDR definition.
    rows_by_id: dict[str, dict[str, object]] = {}
    for record in cdr_wide_df.to_dict(orient="records"):
        sequence_id = str(record["sequence_id"])
        row = rows_by_id.setdefault(sequence_id, {"sequence_id": sequence_id})
        if "sequence" in record:
            row.setdefault("sequence", record["sequence"])
        label = str(record["cdr_label"])
        for region in ("cdr1", "cdr2", "cdr3"):
            column = f"{region}_sequence"
            if column in record:
                row.update(prefixed_cdr_features(record[column], f"{label}_{region}"))
        _add_combined_cdr_features(row, label_prefixes=[label])
    return pd.DataFrame(rows_by_id.values())


def cdr_physchem_features(cdr_wide_df: pd.DataFrame, *, cdr_source: str = "auto") -> pd.DataFrame:
    """Dispatch CDR physicochemical feature generation by input table shape."""

    normalized_source = cdr_source.strip().lower()
    if normalized_source == "auto":
        if "cdr_label" in cdr_wide_df.columns and "cdr1_sequence" in cdr_wide_df.columns:
            normalized_source = "biophi"
        elif any(column.endswith("_cdr1_sequence") for column in cdr_wide_df.columns):
            normalized_source = "biophi"
        else:
            normalized_source = "abnumber"
    if normalized_source == "abnumber":
        return abnumber_cdr_physchem_features(cdr_wide_df)
    if normalized_source == "biophi":
        return biophi_cdr_physchem_features(cdr_wide_df)
    raise ValueError("cdr_source must be one of: auto, abnumber, biophi")


def full_sequence_physchem_features(df: pd.DataFrame, sequence_col: str = "sequence") -> pd.DataFrame:
    """Apply the full basic feature set to an existing sequence table."""

    rows = []
    for record in df.to_dict(orient="records"):
        row = dict(record)
        row.update(basic_sequence_features(record[sequence_col]))
        rows.append(row)
    return pd.DataFrame(rows)


def _add_combined_cdr_features(row: dict[str, object], *, label_prefixes: list[str]) -> None:
    for label in label_prefixes:
        sequences = [
            str(row.get(f"{label}_cdr1_sequence", "")),
            str(row.get(f"{label}_cdr2_sequence", "")),
            str(row.get(f"{label}_cdr3_sequence", "")),
        ]
        combined = "".join(sequences)
        row.update(prefixed_cdr_features(combined, f"{label}_cdr123"))


def _biophi_one_row_wide_physchem_features(cdr_wide_df: pd.DataFrame) -> pd.DataFrame:
    labels = sorted(
        {
            column.rsplit("_cdr1_sequence", 1)[0]
            for column in cdr_wide_df.columns
            if column.endswith("_cdr1_sequence")
        }
    )
    if not labels:
        raise ValueError(
            "BioPhi-compatible CDR input must contain cdr_label/cdr1_sequence columns "
            "or definition-prefixed columns such as imgt_cdr1_sequence."
        )

    rows: list[dict[str, object]] = []
    for record in cdr_wide_df.to_dict(orient="records"):
        row: dict[str, object] = {"sequence_id": str(record["sequence_id"])}
        if "sequence" in record:
            row["sequence"] = record["sequence"]
        for label in labels:
            for region in ("cdr1", "cdr2", "cdr3"):
                column = f"{label}_{region}_sequence"
                if column not in record:
                    continue
                row.update(prefixed_cdr_features(record[column], f"{label}_{region}"))
        _add_combined_cdr_features(row, label_prefixes=labels)
        rows.append(row)
    return pd.DataFrame(rows)
