#!/usr/bin/env python
"""Generate an ISIDASeq VHH feature matrix from one sequence table."""

from __future__ import annotations

import argparse

from cs_copilot.tools.features.vhh_isidaseq import build_isidaseq_features


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate ISIDASeq VHH features.")
    parser.add_argument(
        "--input-csv",
        default="data/vhh/input/vhh_test.csv",
        help="CSV with one row per sequence.",
    )
    parser.add_argument(
        "--cdr-wide-csv",
        default="data/vhh/features/cdr_abnumber/vhh_abnumber_cdrs_wide.csv",
        help="Optional AbNumber CDR wide CSV for CDR-local ISIDASeq blocks.",
    )
    parser.add_argument("--output-dir", default="data/vhh/features/isidaseq")
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--isidaseq-script", default=None)
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--sequence-column", default=None)
    parser.add_argument("--max-sequences", type=int, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = build_isidaseq_features(
        args.input_csv,
        output_dir=args.output_dir,
        output_csv=args.output_csv,
        cdr_wide_csv=args.cdr_wide_csv,
        isidaseq_script=args.isidaseq_script,
        id_column=args.id_column,
        sequence_column=args.sequence_column,
        max_sequences=args.max_sequences,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
