#!/usr/bin/env python
"""Extract AbNumber and BioPhi-compatible VHH CDR tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cs_copilot.tools.features.vhh_cdr import (
    extract_abnumber_cdr_table,
    extract_biophi_compatible_cdr_table,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract VHH CDR1/CDR2/CDR3 tables.")
    parser.add_argument("--input-csv", default="data/vhh/input/vhh_test.csv")
    parser.add_argument("--mode", choices=["abnumber", "biophi", "both"], default="both")
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--sequence-column", default=None)
    parser.add_argument("--abnumber-path", default=None)
    parser.add_argument("--max-sequences", type=int, default=None)
    parser.add_argument("--abnumber-output-dir", default="data/vhh/features/cdr_abnumber")
    parser.add_argument("--biophi-output-dir", default="data/vhh/features/cdr_biophi")
    return parser


def _write_pair(long_df: pd.DataFrame, wide_df: pd.DataFrame, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    long_path = out_dir / f"{stem}_long.csv"
    wide_path = out_dir / f"{stem}_wide.csv"
    long_df.to_csv(long_path, index=False)
    wide_df.to_csv(wide_path, index=False)
    print(f"Wrote {len(long_df)} long rows to {long_path}")
    print(f"Wrote {len(wide_df)} wide rows to {wide_path}")


def main() -> int:
    args = build_parser().parse_args()
    df = pd.read_csv(args.input_csv)
    if args.mode in {"abnumber", "both"}:
        long_df, wide_df, error_df = extract_abnumber_cdr_table(
            df,
            id_column=args.id_column,
            sequence_column=args.sequence_column,
            abnumber_path=args.abnumber_path,
            max_sequences=args.max_sequences,
        )
        _write_pair(long_df, wide_df, Path(args.abnumber_output_dir), "vhh_abnumber_cdrs")
        if not error_df.empty:
            error_path = Path(args.abnumber_output_dir) / "vhh_abnumber_cdr_errors.csv"
            error_df.to_csv(error_path, index=False)
            print(f"Wrote {len(error_df)} AbNumber errors to {error_path}")

    if args.mode in {"biophi", "both"}:
        long_df, wide_df, error_df = extract_biophi_compatible_cdr_table(
            df,
            id_column=args.id_column,
            sequence_column=args.sequence_column,
            abnumber_path=args.abnumber_path,
            max_sequences=args.max_sequences,
        )
        _write_pair(long_df, wide_df, Path(args.biophi_output_dir), "vhh_biophi_cdrs")
        if not error_df.empty:
            error_path = Path(args.biophi_output_dir) / "vhh_biophi_cdr_errors.csv"
            error_df.to_csv(error_path, index=False)
            print(f"Wrote {len(error_df)} BioPhi-compatible errors to {error_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
