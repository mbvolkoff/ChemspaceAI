"""Sequence-only feature helpers for VHH antibody fragments."""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

try:  # Optional; keep a deterministic mass fallback for light installs.
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
except ImportError:  # pragma: no cover - depends on optional BioPython install
    ProteinAnalysis = None


AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
AA_SET = set(AA_ORDER)

KYTE_DOOLITTLE = {
    "I": 4.5,
    "V": 4.2,
    "L": 3.8,
    "F": 2.8,
    "C": 2.5,
    "M": 1.9,
    "A": 1.8,
    "G": -0.4,
    "T": -0.7,
    "S": -0.8,
    "W": -0.9,
    "Y": -1.3,
    "P": -1.6,
    "H": -3.2,
    "E": -3.5,
    "Q": -3.5,
    "D": -3.5,
    "N": -3.5,
    "K": -3.9,
    "R": -4.5,
}

HIC_RESIDUE = {
    "I": 1.70,
    "L": 1.60,
    "V": 1.55,
    "F": 1.75,
    "W": 1.80,
    "Y": 1.05,
    "M": 1.25,
    "C": 0.80,
    "A": 0.75,
    "P": 0.45,
    "G": 0.05,
    "T": -0.20,
    "S": -0.30,
    "N": -0.75,
    "Q": -0.80,
    "H": -0.75,
    "D": -1.25,
    "E": -1.25,
    "K": -1.10,
    "R": -1.30,
}

HYDROPHOBIC = set("AILMFWYVCP")
AROMATIC = set("FWY")
CHARGED = set("DEKRH")
ACIDIC = set("DE")
BASIC = set("KRH")
POLAR = set("STNQDEKRH")

AVG_AA_MASS = {
    "A": 89.09,
    "R": 174.20,
    "N": 132.12,
    "D": 133.10,
    "C": 121.16,
    "Q": 146.15,
    "E": 147.13,
    "G": 75.07,
    "H": 155.16,
    "I": 131.17,
    "L": 131.17,
    "K": 146.19,
    "M": 149.21,
    "F": 165.19,
    "P": 115.13,
    "S": 105.09,
    "T": 119.12,
    "W": 204.23,
    "Y": 181.19,
    "V": 117.15,
}

PATCH_WINDOWS = (5, 7, 9, 11)
CDR_PATCH_WINDOWS = (3, 5, 7)


def normalize_sequence(sequence: object, *, remove_gaps: bool = False) -> str:
    """Return an uppercase amino-acid string with whitespace removed."""

    normalized = re.sub(r"\s+", "", str(sequence).upper())
    if remove_gaps:
        normalized = normalized.replace("-", "")
    if normalized in {"", "NONE", "NAN", "NA", "<NA>"}:
        return ""
    return normalized


def detect_column(
    df: pd.DataFrame,
    preferred: Sequence[str],
    *,
    contains: str | None = None,
) -> str:
    """Find a column by case-insensitive exact match, then optional substring."""

    lower_to_original = {str(col).lower().strip(): str(col) for col in df.columns}
    for name in preferred:
        normalized = str(name).lower().strip()
        if normalized in lower_to_original:
            return lower_to_original[normalized]
    if contains is not None:
        contains_lower = contains.lower()
        matches = [str(col) for col in df.columns if contains_lower in str(col).lower()]
        if matches:
            return matches[0]
    raise KeyError(f"Could not find a column matching {list(preferred)}")


def detect_sequence_id_column(df: pd.DataFrame) -> str:
    return detect_column(
        df, ["sequence-id", "sequence_id", "structure-id", "structure_id", "ID", "id"]
    )


def detect_sequence_column(df: pd.DataFrame) -> str:
    return detect_column(
        df,
        ["VHH sequence", "VHH_sequence", "sequence", "vhh", "heavy", "heavy_sequence"],
        contains="sequence",
    )


def standardize_sequence_dataframe(
    df: pd.DataFrame,
    *,
    id_column: str | None = None,
    sequence_column: str | None = None,
    remove_gaps: bool = False,
    max_sequences: int | None = None,
) -> pd.DataFrame:
    """Return a two-column `sequence_id`/`sequence` table from common CSV shapes."""

    resolved_id = id_column or detect_sequence_id_column(df)
    resolved_sequence = sequence_column or detect_sequence_column(df)
    out = df[[resolved_id, resolved_sequence]].rename(
        columns={resolved_id: "sequence_id", resolved_sequence: "sequence"}
    )
    out = out.copy()
    out["sequence_id"] = out["sequence_id"].astype(str)
    out["sequence"] = out["sequence"].map(
        lambda value: normalize_sequence(value, remove_gaps=remove_gaps)
    )
    if max_sequences is not None:
        out = out.head(int(max_sequences)).copy()
    return out.reset_index(drop=True)


def safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def count_in_set(sequence: str, alphabet: set[str]) -> int:
    return sum(1 for aa in sequence if aa in alphabet)


def mean_scale(sequence: str, scale: dict[str, float]) -> float:
    values = [scale[aa] for aa in sequence if aa in scale]
    return float(np.mean(values)) if values else np.nan


def longest_run(sequence: str, alphabet: set[str]) -> int:
    best = 0
    current = 0
    for aa in sequence:
        if aa in alphabet:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def sliding_patch_features(
    sequence: str,
    window: int,
    scale: dict[str, float],
    prefix: str,
) -> dict[str, float]:
    """Return max/mean/argmax for a sliding-window residue scale."""

    if not sequence:
        return {
            f"{prefix}_w{window}_max": np.nan,
            f"{prefix}_w{window}_mean": np.nan,
            f"{prefix}_w{window}_argmax_0based": np.nan,
        }
    window = min(max(1, int(window)), len(sequence))
    scores = [
        mean_scale(sequence[index : index + window], scale)
        for index in range(0, len(sequence) - window + 1)
    ]
    max_idx = int(np.nanargmax(scores))
    return {
        f"{prefix}_w{window}_max": float(scores[max_idx]),
        f"{prefix}_w{window}_mean": float(np.nanmean(scores)),
        f"{prefix}_w{window}_argmax_0based": max_idx,
    }


def hydrophobic_patch_score(sequence: str, window: int) -> float:
    """Return the strongest local HIC-residue-scale window, normalized by 1.8."""

    if not sequence:
        return 0.0
    window = max(1, min(int(window), len(sequence)))
    best = max(
        mean_scale(sequence[index : index + window], HIC_RESIDUE)
        for index in range(0, len(sequence) - window + 1)
    )
    return float(best) / 1.8


def molecular_weight_proxy(sequence: str) -> float:
    canonical = "".join(aa for aa in sequence if aa in AA_SET)
    if not canonical or len(canonical) != len(sequence):
        return np.nan
    if ProteinAnalysis is not None:
        return float(ProteinAnalysis(canonical).molecular_weight())
    return float(sum(AVG_AA_MASS[aa] for aa in canonical))


def isoelectric_point_proxy(sequence: str) -> float:
    canonical = "".join(aa for aa in sequence if aa in AA_SET)
    if not canonical or len(canonical) != len(sequence) or ProteinAnalysis is None:
        return np.nan
    return float(ProteinAnalysis(canonical).isoelectric_point())


def basic_sequence_features(
    sequence: object,
    *,
    patch_windows: Iterable[int] = PATCH_WINDOWS,
) -> dict[str, float | str]:
    """Compute the current VHH whole-sequence physicochemical descriptor set."""

    sequence = normalize_sequence(sequence)
    n = len(sequence)
    invalid = "".join(sorted(set(sequence) - AA_SET))
    aa_counts = {aa: sequence.count(aa) for aa in AA_ORDER}

    acidic_count = count_in_set(sequence, ACIDIC)
    basic_count = count_in_set(sequence, BASIC)
    charged_count = count_in_set(sequence, CHARGED)
    hydrophobic_count = count_in_set(sequence, HYDROPHOBIC)
    aromatic_count = count_in_set(sequence, AROMATIC)
    polar_count = count_in_set(sequence, POLAR)
    molecular_weight = molecular_weight_proxy(sequence)

    features: dict[str, float | str] = {
        "sequence_length": n,
        "invalid_aa_count": len(invalid),
        "invalid_aa_set": invalid,
        "hydrophobic_count": hydrophobic_count,
        "hydrophobic_fraction": safe_divide(hydrophobic_count, n),
        "aromatic_count": aromatic_count,
        "aromatic_fraction": safe_divide(aromatic_count, n),
        "charged_count": charged_count,
        "charged_fraction": safe_divide(charged_count, n),
        "acidic_count": acidic_count,
        "acidic_fraction": safe_divide(acidic_count, n),
        "basic_count": basic_count,
        "basic_fraction": safe_divide(basic_count, n),
        "polar_count": polar_count,
        "polar_fraction": safe_divide(polar_count, n),
        "net_charge_proxy": basic_count - acidic_count,
        "net_charge_density_proxy": safe_divide(basic_count - acidic_count, n),
        "abs_net_charge_density_proxy": abs(safe_divide(basic_count - acidic_count, n)),
        "gravy_kd": mean_scale(sequence, KYTE_DOOLITTLE),
        "hic_residue_mean": mean_scale(sequence, HIC_RESIDUE),
        "molecular_weight_da": molecular_weight,
        "molecular_weight_per_residue_da": safe_divide(molecular_weight, n),
        "isoelectric_point_proxy": isoelectric_point_proxy(sequence),
        "longest_hydrophobic_run": longest_run(sequence, HYDROPHOBIC),
        "longest_aromatic_run": longest_run(sequence, AROMATIC),
    }

    for aa in AA_ORDER:
        features[f"aa_count_{aa}"] = aa_counts[aa]
        features[f"aa_frac_{aa}"] = safe_divide(aa_counts[aa], n)

    for window in patch_windows:
        features.update(sliding_patch_features(sequence, int(window), KYTE_DOOLITTLE, "kd_patch"))
        features.update(sliding_patch_features(sequence, int(window), HIC_RESIDUE, "hic_patch"))

    return features


def make_basic_feature_table(
    df: pd.DataFrame,
    *,
    id_column: str | None = None,
    sequence_column: str | None = None,
    metadata_columns: Sequence[str] | None = None,
    max_sequences: int | None = None,
) -> pd.DataFrame:
    """Build a feature table with `sequence_id`, `sequence`, metadata, and descriptors."""

    resolved_id = id_column or detect_sequence_id_column(df)
    resolved_sequence = sequence_column or detect_sequence_column(df)
    metadata_columns = list(metadata_columns or [])
    missing_metadata = [column for column in metadata_columns if column not in df.columns]
    if missing_metadata:
        raise ValueError(f"metadata_columns are missing from input: {missing_metadata}")

    rows: list[dict[str, object]] = []
    working = df.head(int(max_sequences)).copy() if max_sequences is not None else df
    for record in working.to_dict(orient="records"):
        sequence = normalize_sequence(record[resolved_sequence])
        row = {column: record[column] for column in metadata_columns}
        row["sequence_id"] = str(record[resolved_id])
        row["sequence"] = sequence
        row.update(basic_sequence_features(sequence))
        rows.append(row)
    return pd.DataFrame(rows)


def feature_column_count(df: pd.DataFrame) -> int:
    metadata = {"sequence_id", "sequence", "dataset", "chain_role", "invalid_aa_set"}
    return len([col for col in df.columns if col not in metadata])
