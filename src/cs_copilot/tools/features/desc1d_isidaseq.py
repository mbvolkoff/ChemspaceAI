"""ISIDASeq wrappers for single-table VHH sequence feature matrices."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from .desc1d_sequence import normalize_sequence, standardize_sequence_dataframe

AA_PATTERN = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

FULL_SEQUENCE_BLOCKS = [
    {
        "scope": "full",
        "sequence_col": "sequence",
        "name": "full_aa_kmer_1_2_counts",
        "descriptor_type": 1,
        "min_length": 1,
        "max_length": 2,
        "flavor": 0,
    },
    {
        "scope": "full",
        "sequence_col": "sequence",
        "name": "full_aa_kmer_1_2_normalized",
        "descriptor_type": 3,
        "min_length": 1,
        "max_length": 2,
        "flavor": 0,
    },
    {
        "scope": "full",
        "sequence_col": "sequence",
        "name": "full_conjoint_triad_3mer_counts",
        "descriptor_type": 1,
        "min_length": 3,
        "max_length": 3,
        "flavor": 4,
    },
    {
        "scope": "full",
        "sequence_col": "sequence",
        "name": "full_pnh_3mer_counts",
        "descriptor_type": 1,
        "min_length": 3,
        "max_length": 3,
        "flavor": 5,
    },
]

CDR_BLOCKS = [
    {
        "scope": region,
        "sequence_col": f"imgt_{region}",
        "name": f"imgt_{region}_aa_kmer_1_2_normalized",
        "descriptor_type": 3,
        "min_length": 1,
        "max_length": 2,
        "flavor": 0,
    }
    for region in ("cdr1", "cdr2", "cdr3")
] + [
    {
        "scope": region,
        "sequence_col": f"imgt_{region}",
        "name": f"imgt_{region}_pnh_2mer_counts",
        "descriptor_type": 1,
        "min_length": 2,
        "max_length": 2,
        "flavor": 5,
    }
    for region in ("cdr1", "cdr2", "cdr3")
]

FEATURE_BLOCKS = FULL_SEQUENCE_BLOCKS + CDR_BLOCKS


def clean_isidaseq_sequence(value: object) -> str:
    return normalize_sequence(value, remove_gaps=True)


def sequence_sha1(sequence: str) -> str:
    return hashlib.sha1(sequence.encode("utf-8")).hexdigest()


def discover_isidaseq_script(start: Path | None = None) -> Path:
    start = (start or Path.cwd()).resolve()
    candidates = []
    for candidate in [start, *start.parents]:
        candidates.append(candidate / "isidaseq" / "src" / "ISIDASeq.py")
        candidates.append(candidate.parent / "isidaseq" / "src" / "ISIDASeq.py")
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find ISIDASeq.py. Provide isidaseq_script or clone ISIDASeq at "
        "`isidaseq/src/ISIDASeq.py` near the project root."
    )


def load_isidaseq_module(script_path: str | Path | None = None):
    resolved_path = Path(script_path).resolve() if script_path else discover_isidaseq_script()
    spec = importlib.util.spec_from_file_location("local_isidaseq", resolved_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load ISIDASeq from {resolved_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        has_np_str = hasattr(module.np, "str")
    if not has_np_str:
        module.np.str = str
    return module


def prepare_isidaseq_input(
    input_csv: str | Path,
    *,
    cdr_wide_csv: str | Path | None = None,
    id_column: str | None = None,
    sequence_column: str | None = None,
    max_sequences: int | None = None,
) -> pd.DataFrame:
    raw = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    seq_df = standardize_sequence_dataframe(
        raw,
        id_column=id_column,
        sequence_column=sequence_column,
        remove_gaps=True,
        max_sequences=max_sequences,
    )
    seq_df["sequence_length"] = seq_df["sequence"].str.len()
    seq_df["sequence_sha1"] = seq_df["sequence"].map(sequence_sha1)
    seq_df["valid_sequence"] = seq_df["sequence"].map(
        lambda seq: bool(seq and AA_PATTERN.fullmatch(seq))
    )
    invalid = seq_df.loc[~seq_df["valid_sequence"], ["sequence_id", "sequence"]]
    if not invalid.empty:
        raise ValueError(f"Invalid sequences:\n{invalid.to_string(index=False)}")

    if cdr_wide_csv is not None and Path(cdr_wide_csv).exists():
        cdr_wide = pd.read_csv(cdr_wide_csv, dtype=str, keep_default_na=False)
        cdr_wide["sequence_id"] = cdr_wide["sequence_id"].astype(str)
        cdr_cols = [
            "sequence_id",
            "imgt_cdr1",
            "imgt_cdr2",
            "imgt_cdr3",
            "imgt_cdr1_len",
            "imgt_cdr2_len",
            "imgt_cdr3_len",
        ]
        missing_cols = [col for col in cdr_cols if col not in cdr_wide.columns]
        if missing_cols:
            raise KeyError(f"Missing CDR columns in {cdr_wide_csv}: {missing_cols}")
        seq_df = seq_df.merge(cdr_wide[cdr_cols], on="sequence_id", how="left")
        for region in ("cdr1", "cdr2", "cdr3"):
            seq_df[f"imgt_{region}"] = seq_df[f"imgt_{region}"].map(clean_isidaseq_sequence)
            seq_df[f"imgt_{region}_len"] = pd.to_numeric(
                seq_df[f"imgt_{region}_len"], errors="coerce"
            )
    return seq_df.reset_index(drop=True)


def write_seq_file(df: pd.DataFrame, sequence_col: str, path: Path) -> Path:
    sequences = df[sequence_col].astype(str).tolist()
    if any(not seq for seq in sequences):
        missing = df.loc[df[sequence_col].astype(str).eq(""), "sequence_id"].tolist()
        raise ValueError(f"Empty sequences found for {sequence_col}: {missing[:10]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sequences) + "\n")
    return path


def read_isidaseq_header(hdr_path: str | Path) -> list[str]:
    path = Path(hdr_path)
    features = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        features.append(line.split(".", 1)[1].strip() if "." in line else line.strip())
    return features


def parse_isidaseq_csv(
    csv_path: str | Path,
    hdr_path: str | Path,
    sequence_ids: list[str],
    feature_prefix: str,
) -> pd.DataFrame:
    features = read_isidaseq_header(hdr_path)
    raw = pd.read_csv(csv_path, header=None)
    if len(raw) != len(sequence_ids):
        raise ValueError(f"{csv_path} has {len(raw)} rows but expected {len(sequence_ids)}")

    matrix = raw.iloc[:, 1:].copy()
    if matrix.shape[1] != len(features):
        raise ValueError(
            f"{csv_path} has {matrix.shape[1]} features but {hdr_path} has {len(features)} headers"
        )

    def parse_value(value: object) -> float:
        text = str(value)
        if ":" in text:
            text = text.split(":", 1)[1]
        return float(text)

    matrix = (
        matrix.map(parse_value)
        if hasattr(matrix, "map")
        else matrix.apply(lambda column: column.map(parse_value))
    )
    matrix.columns = [f"{feature_prefix}__{feature}" for feature in features]
    matrix.insert(0, "sequence_id", sequence_ids)
    return matrix


def run_isidaseq(
    isidaseq_module: Any,
    input_seq_path: Path,
    output_prefix: Path,
    *,
    name: str,
    descriptor_type: int,
    sequence_ids: list[str],
    min_length: int | None = None,
    max_length: int | None = None,
    shift: int = 1,
    flavor: int = 0,
    accept_non_alpha: bool = False,
    buffer_size: int = 1000,
) -> pd.DataFrame:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".csv", ".hdr", ".tmp"):
        path = output_prefix.with_suffix(suffix)
        if path.exists():
            path.unlink()

    if descriptor_type in {1, 2, 3, 4, 5, 6}:
        if min_length is None or max_length is None:
            raise ValueError("k-mer descriptors require min_length and max_length")
        min_lengths = [min_length]
        max_lengths = [max_length]
    else:
        min_lengths = []
        max_lengths = []

    with input_seq_path.open("r") as input_handle:
        isidaseq_module.main(
            input_file=input_handle,
            output_file=str(output_prefix),
            header_file=None,
            types=[descriptor_type],
            min_lengths=min_lengths,
            max_lengths=max_lengths,
            shifts=[shift],
            steps=[],
            levels=[],
            revcomps=[False],
            flavors=[flavor],
            file_format="csv",
            buffer_size=buffer_size,
            accept_non_alpha=accept_non_alpha,
            contig=False,
        )

    return parse_isidaseq_csv(
        csv_path=output_prefix.with_suffix(".csv"),
        hdr_path=output_prefix.with_suffix(".hdr"),
        sequence_ids=sequence_ids,
        feature_prefix=name,
    )


def build_isidaseq_features(
    input_csv: str | Path,
    *,
    output_dir: str | Path,
    output_csv: str | Path | None = None,
    cdr_wide_csv: str | Path | None = None,
    isidaseq_script: str | Path | None = None,
    id_column: str | None = None,
    sequence_column: str | None = None,
    max_sequences: int | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    raw_dir = output_dir / "raw"
    table_dir = output_dir / "tables"
    input_dir = output_dir / "inputs"
    for directory in (output_dir, raw_dir, table_dir, input_dir):
        directory.mkdir(parents=True, exist_ok=True)

    metadata = prepare_isidaseq_input(
        input_csv,
        cdr_wide_csv=cdr_wide_csv,
        id_column=id_column,
        sequence_column=sequence_column,
        max_sequences=max_sequences,
    )
    isidaseq_module = load_isidaseq_module(isidaseq_script)
    feature_blocks = [
        block
        for block in FEATURE_BLOCKS
        if block["sequence_col"] in metadata.columns
        and not metadata[block["sequence_col"]].astype(str).eq("").any()
    ]

    feature_manifest = []
    feature_tables: list[pd.DataFrame] = []
    sequence_ids = metadata["sequence_id"].astype(str).tolist()

    for block in feature_blocks:
        name = block["name"]
        sequence_col = block["sequence_col"]
        input_seq = input_dir / f"{name}.seq"
        write_seq_file(metadata[["sequence_id", sequence_col]], sequence_col, input_seq)
        run_kwargs = {
            key: value for key, value in block.items() if key not in {"scope", "sequence_col"}
        }
        feature_table = run_isidaseq(
            isidaseq_module,
            input_seq,
            raw_dir / name,
            sequence_ids=sequence_ids,
            **run_kwargs,
        )
        feature_table.to_csv(table_dir / f"{name}.csv", index=False)
        feature_tables.append(feature_table)
        feature_manifest.append(
            {
                "feature_block": name,
                "scope": block["scope"],
                "sequence_col": sequence_col,
                "descriptor_type": block["descriptor_type"],
                "min_length": block.get("min_length"),
                "max_length": block.get("max_length"),
                "flavor": block.get("flavor", 0),
                "rows": len(feature_table),
                "features": feature_table.shape[1] - 1,
                "table": str(table_dir / f"{name}.csv"),
            }
        )

    matrix = _build_isidaseq_matrix(metadata, feature_tables)
    # Namespace the ISIDASeq descriptor columns with ``desc1d_`` (the 1D analogue of
    # ``desc3d_``) so identifiers/metadata are never treated as descriptors.
    matrix = matrix.rename(
        columns={
            col: f"desc1d_{col}"
            for col in matrix.columns
            if "__" in col and not col.startswith("desc1d_")
        }
    )
    feature_cols = [col for col in matrix.columns if "__" in col]
    if feature_cols and matrix[feature_cols].isna().any().any():
        raise ValueError("ISIDASeq feature matrix contains NaN feature values")

    matrix_path = (
        Path(output_csv) if output_csv is not None else output_dir / "desc1d_isidaseq_features.csv"
    )
    manifest_path = output_dir / "feature_manifest.csv"
    metadata_path = output_dir / "metadata.csv"
    summary_path = output_dir / "featurization_summary.csv"
    matrix.to_csv(matrix_path, index=False)
    metadata.to_csv(metadata_path, index=False)
    manifest_df = pd.DataFrame(feature_manifest)
    manifest_df.to_csv(manifest_path, index=False)
    summary_df = _isidaseq_summary(matrix, feature_cols)
    summary_df.to_csv(summary_path, index=False)

    return {
        "output_csv": str(matrix_path),
        "feature_manifest_csv": str(manifest_path),
        "metadata_csv": str(metadata_path),
        "summary_csv": str(summary_path),
        "rows_out": int(len(matrix)),
        "feature_columns": int(len(feature_cols)),
        "feature_blocks": [row["feature_block"] for row in feature_manifest],
    }


def _build_isidaseq_matrix(
    metadata: pd.DataFrame, feature_tables: list[pd.DataFrame]
) -> pd.DataFrame:
    meta_columns = [
        "sequence_id",
        "sequence_length",
        "imgt_cdr1_len",
        "imgt_cdr2_len",
        "imgt_cdr3_len",
        "sequence",
        "imgt_cdr1",
        "imgt_cdr2",
        "imgt_cdr3",
    ]
    matrix = metadata[[col for col in meta_columns if col in metadata.columns]].copy()
    for feature_table in feature_tables:
        matrix = matrix.merge(feature_table, on="sequence_id", how="left")
    return matrix


def _isidaseq_summary(matrix: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    if feature_cols:
        variance = matrix[feature_cols].var(axis=0)
        zero_variance = int((variance == 0).sum())
        low_variance = int((variance < 1e-8).sum())
    else:
        zero_variance = 0
        low_variance = 0
    return pd.DataFrame(
        [
            {"metric": "rows", "value": len(matrix)},
            {"metric": "feature_columns", "value": len(feature_cols)},
            {"metric": "zero_variance_features", "value": zero_variance},
            {"metric": "near_zero_variance_features", "value": low_variance},
        ]
    )
