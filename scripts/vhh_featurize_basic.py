#!/usr/bin/env python
"""Generate basic VHH sequence features from a CSV file."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cs_copilot.tools.features.vhh_sequence import make_basic_feature_table


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate basic VHH sequence features.")
    parser.add_argument("--input-csv", default="data/vhh/input/vhh_test.csv")
    parser.add_argument(
        "--output-csv", default="data/vhh/features/basic/vhh_basic_sequence_features.csv"
    )
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--sequence-column", default=None)
    parser.add_argument("--max-sequences", type=int, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    input_csv = Path(args.input_csv)
    output_csv = Path(args.output_csv)
    df = pd.read_csv(input_csv)
    features = make_basic_feature_table(
        df,
        id_column=args.id_column,
        sequence_column=args.sequence_column,
        max_sequences=args.max_sequences,
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_csv, index=False)
    print(f"Wrote {len(features)} rows to {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
