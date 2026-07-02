#!/usr/bin/env python
"""Join precomputed VHH sequence feature tables into a matrix."""

from __future__ import annotations

import argparse

from cs_copilot.tools.features.vhh_matrix import build_sequence_feature_matrix_from_csvs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a VHH sequence feature matrix.")
    parser.add_argument("--base-csv", required=True)
    parser.add_argument("--feature-csv", action="append", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--join-on", action="append", default=None)
    parser.add_argument("--base-column", action="append", default=None)
    parser.add_argument("--fail-on-duplicate-feature-columns", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = build_sequence_feature_matrix_from_csvs(
        args.base_csv,
        args.feature_csv,
        output_csv=args.output_csv,
        join_on=args.join_on,
        base_columns_to_keep=args.base_column,
        drop_duplicate_feature_columns=not args.fail_on_duplicate_feature_columns,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
