"""CDR extraction helpers for VHH sequence featurization."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from .desc1d_sequence import standardize_sequence_dataframe

NUMBERING_SCHEME = "imgt"
BIOPHI_CDR_CONFIGS = [
    {"cdr_label": "kabat", "scheme": "kabat", "cdr_definition": "kabat"},
    {"cdr_label": "chothia", "scheme": "chothia", "cdr_definition": "chothia"},
    {"cdr_label": "imgt", "scheme": "imgt", "cdr_definition": "imgt"},
    {"cdr_label": "north", "scheme": "chothia", "cdr_definition": "north"},
]
CDR_REGIONS = ("CDR1", "CDR2", "CDR3")


def _import_abnumber(abnumber_path: str | None = None):
    if abnumber_path and str(abnumber_path) not in sys.path:
        sys.path.insert(0, str(abnumber_path))
    try:
        from abnumber import SUPPORTED_CDR_DEFINITIONS, SUPPORTED_SCHEMES, Chain
        from abnumber.exceptions import ChainParseError
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "AbNumber is required for VHH CDR extraction. Install it with "
            "`uv sync --extra desc1d`, `pip install abnumber`, or provide a local "
            "AbNumber checkout path."
        ) from exc
    return Chain, ChainParseError, SUPPORTED_CDR_DEFINITIONS, SUPPORTED_SCHEMES


def resolve_abnumber_cdr_definitions(abnumber_path: str | None = None) -> dict[str, str]:
    _, _, supported_cdr_definitions, _ = _import_abnumber(abnumber_path)
    martin_backend = "martin" if "martin" in supported_cdr_definitions else "north"
    return {
        "imgt": "imgt",
        "kabat": "kabat",
        "chothia": "chothia",
        "martin": martin_backend,
    }


def positions_text(position_dict: Any) -> str:
    return " ".join(position.format() for position in position_dict.keys())


def _validate_supported_configs(
    configs: Sequence[dict[str, str]], abnumber_path: str | None = None
) -> None:
    _, _, supported_cdr_definitions, supported_schemes = _import_abnumber(abnumber_path)
    unsupported = [
        config
        for config in configs
        if config["scheme"] not in supported_schemes
        or config["cdr_definition"] not in supported_cdr_definitions
    ]
    if unsupported:
        raise ValueError(f"Unsupported AbNumber CDR configuration(s): {unsupported}")


def extract_abnumber_cdr_table(
    df: pd.DataFrame,
    *,
    id_column: str | None = None,
    sequence_column: str | None = None,
    numbering_scheme: str = NUMBERING_SCHEME,
    cdr_definitions: dict[str, str] | None = None,
    abnumber_path: str | None = None,
    max_sequences: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract AbNumber CDR tables in long, wide, and error forms."""

    Chain, _, supported_cdr_definitions, supported_schemes = _import_abnumber(abnumber_path)
    if numbering_scheme not in supported_schemes:
        raise ValueError(f"Unsupported AbNumber numbering scheme: {numbering_scheme}")

    cdr_definitions = cdr_definitions or resolve_abnumber_cdr_definitions(abnumber_path)
    unsupported_definitions = sorted(set(cdr_definitions.values()) - set(supported_cdr_definitions))
    if unsupported_definitions:
        raise ValueError(f"Unsupported AbNumber CDR definitions: {unsupported_definitions}")

    seq_df = standardize_sequence_dataframe(
        df,
        id_column=id_column,
        sequence_column=sequence_column,
        max_sequences=max_sequences,
    )
    rows: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    for record in seq_df.itertuples(index=False):
        for cdr_label, cdr_definition in cdr_definitions.items():
            try:
                chain = Chain(
                    record.sequence,
                    scheme=numbering_scheme,
                    cdr_definition=cdr_definition,
                    name=record.sequence_id,
                )
                rows.append(
                    {
                        "sequence_id": record.sequence_id,
                        "cdr_label": cdr_label,
                        "abnumber_scheme": numbering_scheme,
                        "abnumber_cdr_definition": cdr_definition,
                        "chain_type": chain.chain_type,
                        "cdr1": chain.cdr1_seq,
                        "cdr2": chain.cdr2_seq,
                        "cdr3": chain.cdr3_seq,
                        "cdr1_len": len(chain.cdr1_seq),
                        "cdr2_len": len(chain.cdr2_seq),
                        "cdr3_len": len(chain.cdr3_seq),
                        "cdr1_positions": positions_text(chain.cdr1_dict),
                        "cdr2_positions": positions_text(chain.cdr2_dict),
                        "cdr3_positions": positions_text(chain.cdr3_dict),
                        "sequence": record.sequence,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - preserve row-level parse failures
                errors.append(
                    {
                        "sequence_id": record.sequence_id,
                        "cdr_label": cdr_label,
                        "abnumber_cdr_definition": cdr_definition,
                        "error": repr(exc),
                    }
                )

    cdr_long_df = pd.DataFrame(rows)
    error_df = pd.DataFrame(errors)
    cdr_wide_df = abnumber_long_to_wide(seq_df, cdr_long_df, cdr_definitions)
    return cdr_long_df, cdr_wide_df, error_df


def abnumber_long_to_wide(
    seq_df: pd.DataFrame,
    cdr_long_df: pd.DataFrame,
    cdr_definitions: dict[str, str] | None = None,
) -> pd.DataFrame:
    value_columns = [
        "cdr1",
        "cdr2",
        "cdr3",
        "cdr1_len",
        "cdr2_len",
        "cdr3_len",
        "cdr1_positions",
        "cdr2_positions",
        "cdr3_positions",
    ]
    cdr_definitions = cdr_definitions or resolve_abnumber_cdr_definitions()
    cdr_wide_df = seq_df.copy()
    if cdr_long_df.empty:
        return cdr_wide_df
    for cdr_label in cdr_definitions:
        part = cdr_long_df.loc[
            cdr_long_df["cdr_label"] == cdr_label, ["sequence_id", *value_columns]
        ]
        part = part.rename(columns={column: f"{cdr_label}_{column}" for column in value_columns})
        cdr_wide_df = cdr_wide_df.merge(part, on="sequence_id", how="left")
    return cdr_wide_df


def extract_biophi_compatible_cdr_table(
    df: pd.DataFrame,
    *,
    id_column: str | None = None,
    sequence_column: str | None = None,
    configs: Sequence[dict[str, str]] | None = None,
    abnumber_path: str | None = None,
    max_sequences: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract BioPhi-compatible CDR tables using AbNumber scheme/definition choices."""

    Chain, ChainParseError, _, _ = _import_abnumber(abnumber_path)
    configs = list(configs or BIOPHI_CDR_CONFIGS)
    _validate_supported_configs(configs, abnumber_path=abnumber_path)
    seq_df = standardize_sequence_dataframe(
        df,
        id_column=id_column,
        sequence_column=sequence_column,
        max_sequences=max_sequences,
    )

    rows: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    for record in seq_df.itertuples(index=False):
        for config in configs:
            try:
                chain = Chain(
                    record.sequence,
                    scheme=config["scheme"],
                    cdr_definition=config["cdr_definition"],
                    name=record.sequence_id,
                )
                for region in CDR_REGIONS:
                    region_dict = chain.regions[region]
                    positions = list(region_dict.keys())
                    cdr_sequence = "".join(region_dict.values())
                    rows.append(
                        {
                            "sequence_id": record.sequence_id,
                            "cdr_label": config["cdr_label"],
                            "biophi_scheme": config["scheme"],
                            "biophi_cdr_definition": config["cdr_definition"],
                            "chain_type": chain.chain_type,
                            "region": region,
                            "cdr_sequence": cdr_sequence,
                            "cdr_length": len(cdr_sequence),
                            "start_position": positions[0].format() if positions else "",
                            "end_position": positions[-1].format() if positions else "",
                            "positions": " ".join(position.format() for position in positions),
                            "sequence": record.sequence,
                        }
                    )
            except ChainParseError as exc:
                errors.append(
                    {
                        "sequence_id": record.sequence_id,
                        "cdr_label": config["cdr_label"],
                        "error": repr(exc),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - preserve row-level parse failures
                errors.append(
                    {
                        "sequence_id": record.sequence_id,
                        "cdr_label": config["cdr_label"],
                        "error": repr(exc),
                    }
                )

    cdr_long_df = pd.DataFrame(rows)
    error_df = pd.DataFrame(errors)
    cdr_wide_df = biophi_long_to_wide(cdr_long_df)
    return cdr_long_df, cdr_wide_df, error_df


def biophi_long_to_wide(cdr_long_df: pd.DataFrame) -> pd.DataFrame:
    if cdr_long_df.empty:
        return pd.DataFrame()
    rows_by_id: dict[str, dict[str, object]] = {}
    for record in cdr_long_df.to_dict(orient="records"):
        sequence_id = str(record["sequence_id"])
        row = rows_by_id.setdefault(sequence_id, {"sequence_id": sequence_id})
        if "sequence" in record:
            row.setdefault("sequence", record["sequence"])

        label = str(record["cdr_label"]).lower()
        region = str(record["region"]).lower()
        row.setdefault(f"{label}_biophi_scheme", record.get("biophi_scheme", ""))
        row.setdefault(
            f"{label}_biophi_cdr_definition",
            record.get("biophi_cdr_definition", ""),
        )
        row.setdefault(f"{label}_chain_type", record.get("chain_type", ""))
        row[f"{label}_{region}_sequence"] = record.get("cdr_sequence", "")
        row[f"{label}_{region}_length"] = record.get("cdr_length", 0)
        row[f"{label}_{region}_start_position"] = record.get("start_position", "")
        row[f"{label}_{region}_end_position"] = record.get("end_position", "")
        row[f"{label}_{region}_positions"] = record.get("positions", "")

    return pd.DataFrame(rows_by_id.values())


def default_local_abnumber_path(start: Path | None = None) -> str | None:
    """Return a nearby AbNumber checkout path when one exists."""

    start = (start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        path = candidate / "AbNumber"
        if path.exists():
            return str(path)
    return None
