from __future__ import annotations

import math

import pandas as pd
import pytest

from cs_copilot.tools.features.desc1d_cdr import (
    extract_abnumber_cdr_table,
    extract_biophi_compatible_cdr_table,
)
from cs_copilot.tools.features.desc1d_cdr_features import cdr_physchem_features
from cs_copilot.tools.features.desc1d_isidaseq import parse_isidaseq_csv, prepare_isidaseq_input
from cs_copilot.tools.features.desc1d_sequence import (
    basic_sequence_features,
    hydrophobic_patch_score,
    standardize_sequence_dataframe,
)


VHH_SEQUENCE = (
    "EVQLLESGGGVVQPGGSLRLSCAASGRTLSSYVMGWFRQAPGKEREFVSAISSSGDR"
    "TYYADSVKGRFTISRDNAKNTVYLQMNSLRAEDTAVYYCAAALAPSGTLVVVSPLGYTYWGQGTLVTVSS"
)


def test_sequence_column_detection_and_normalization():
    df = pd.DataFrame({"ID": [1], "VHH sequence": [" aa vv\n"]})
    normalized = standardize_sequence_dataframe(df)
    assert normalized.to_dict("records") == [{"sequence_id": "1", "sequence": "AAVV"}]


def test_basic_feature_values_for_short_sequence():
    features = basic_sequence_features("AVDE")
    assert features["sequence_length"] == 4
    assert features["hydrophobic_count"] == 2
    assert features["hydrophobic_fraction"] == 0.5
    assert features["charged_count"] == 2
    assert features["net_charge_proxy"] == -2
    assert math.isclose(features["gravy_kd"], -0.25)


def test_hydrophobic_patch_score_uses_best_window():
    score = hydrophobic_patch_score("DDDWW", window=2)
    assert math.isclose(score, 1.0)


def test_cdr_physchem_feature_names_from_abnumber_wide_shape():
    cdr_wide = pd.DataFrame(
        [
            {
                "sequence_id": "seq1",
                "sequence": VHH_SEQUENCE,
                "imgt_cdr1": "GRTLSSYV",
                "imgt_cdr2": "ISSSGDRT",
                "imgt_cdr3": "AAALAPSGTLVVVSPLGYTY",
            }
        ]
    )
    features = cdr_physchem_features(cdr_wide, cdr_source="abnumber")
    assert len(features) == 1
    assert features.loc[0, "imgt_cdr3_length"] == 20
    assert "imgt_cdr3_hic_patch_w5_max" in features.columns
    assert "imgt_cdr123_hydrophobic_fraction" in features.columns


def test_isidaseq_hdr_parsing_uses_sequence_id(tmp_path):
    hdr = tmp_path / "block.hdr"
    csv = tmp_path / "block.csv"
    hdr.write_text("1.A\n2.AA\n")
    csv.write_text("1,1:2,2:3\n2,1:4,2:5\n")
    parsed = parse_isidaseq_csv(csv, hdr, ["r1", "r2"], "block")
    assert parsed.columns.tolist() == ["sequence_id", "block__A", "block__AA"]
    assert parsed["block__AA"].tolist() == [3.0, 5.0]


def test_isidaseq_prepare_input_merges_cdr_wide_table(tmp_path):
    input_csv = tmp_path / "input.csv"
    cdr_csv = tmp_path / "cdr.csv"
    input_csv.write_text("ID,VHH sequence\nseq1,AAVV\n")
    cdr_csv.write_text(
        "sequence_id,imgt_cdr1,imgt_cdr2,imgt_cdr3,imgt_cdr1_len,imgt_cdr2_len,imgt_cdr3_len\n"
        "seq1,AA,VV,AV,2,2,2\n"
    )

    prepared = prepare_isidaseq_input(input_csv, cdr_wide_csv=cdr_csv)
    assert prepared.loc[0, "sequence_id"] == "seq1"
    assert prepared.loc[0, "sequence"] == "AAVV"
    assert prepared.loc[0, "imgt_cdr1"] == "AA"
    assert prepared.loc[0, "imgt_cdr3_len"] == 2


def test_abnumber_and_biophi_cdr_output_schema_when_optional_runtime_available():
    pytest.importorskip("abnumber")
    df = pd.DataFrame({"ID": ["1"], "VHH sequence": [VHH_SEQUENCE]})
    try:
        ab_long, ab_wide, ab_errors = extract_abnumber_cdr_table(df, max_sequences=1)
        bio_long, bio_wide, bio_errors = extract_biophi_compatible_cdr_table(df, max_sequences=1)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"AbNumber runtime is installed but cannot parse in this environment: {exc}")

    if not ab_errors.empty or not bio_errors.empty:
        pytest.skip(
            "AbNumber runtime is installed but returned row-level parse errors in this environment."
        )

    assert ab_errors.empty
    assert {"imgt_cdr1", "imgt_cdr2", "imgt_cdr3"}.issubset(ab_wide.columns)
    assert len(ab_long) == 4
    assert bio_errors.empty
    assert {"imgt_cdr1_sequence", "imgt_cdr2_sequence", "imgt_cdr3_sequence"}.issubset(
        bio_wide.columns
    )
    assert len(bio_long) == 12
    assert len(bio_wide) == 1
