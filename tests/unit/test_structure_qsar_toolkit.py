#!/usr/bin/env python
# coding: utf-8
"""Tests for the structure QSAR toolkit and its non-SMILES QSAR wiring.

Covers: sequence curation + dedup, the fold/featurize/merge orchestration and
the inference-prep orchestrator (both with mocked heavy steps), the training
guardrails that force a random split on non-SMILES precomputed features, and the
inference skip-SMILES detection.
"""

import pandas as pd
import pytest

import cs_copilot.tools as tools
import cs_copilot.tools.structure.structure_qsar_toolkit as sqt
from cs_copilot.mcp.tools_registry import all_specs
from cs_copilot.tools.structure.structure_qsar_toolkit import (
    STRUCTURE_ID_COLUMN,
    StructureQSARError,
    StructureQSARToolkit,
    _coerce_sequences,
    _coerce_target_columns,
    _dedup_sequences,
    _identify_sequence_column,
    _identify_target_columns,
)


# --------------------------------------------------------------------------- #
# Exports + registration
# --------------------------------------------------------------------------- #
def test_public_export_and_toolkit_registration():
    assert tools.StructureQSARToolkit is StructureQSARToolkit
    assert issubclass(StructureQSARError, Exception)
    toolkit = StructureQSARToolkit()
    assert toolkit.name == "structure_qsar"
    for method in (
        "curate_sequence_dataset",
        "prepare_structure_qsar_dataset",
        "predict_sequences",
    ):
        assert method in toolkit.functions


def test_mcp_specs_registered():
    names = [spec.mcp_name for spec in all_specs()]
    for method in (
        "curate_sequence_dataset",
        "prepare_structure_qsar_dataset",
        "predict_sequences",
    ):
        assert method in names


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def test_coerce_sequences_handles_single_and_list():
    assert _coerce_sequences("AAA") == ["AAA"]
    assert _coerce_sequences(["AAA", "  ", "BBB", ""]) == ["AAA", "BBB"]
    assert _coerce_sequences(None) == []


def test_coerce_target_columns():
    assert _coerce_target_columns(None) == []
    assert _coerce_target_columns("y") == ["y"]
    assert _coerce_target_columns(["a", "b"]) == ["a", "b"]


def test_identify_sequence_and_target_columns():
    df = pd.DataFrame({"seq": ["A"], "pIC50": [1.0], "name": ["x"]})
    assert _identify_sequence_column(list(df.columns), None) == "seq"
    assert _identify_sequence_column(list(df.columns), "pIC50") == "pIC50"
    assert _identify_target_columns(df, "seq", None) == ["pIC50"]
    assert _identify_target_columns(df, "seq", ["pIC50"]) == ["pIC50"]


def test_dedup_sequences_aggregates_and_drops_conflicts():
    df = pd.DataFrame(
        {
            "sequence": ["AA", "AA", "CC", "DD", "DD"],
            "y": [1.0, 1.2, 2.0, 5.0, 9.0],
        }
    )
    result = _dedup_sequences(df, "sequence", ["y"], "regression", conflict_threshold=1.0)
    out = result["dataframe"].set_index("sequence")["y"].to_dict()
    # AA within threshold -> mean; CC unique; DD spread 4.0 > 1.0 -> dropped.
    assert out["AA"] == pytest.approx(1.1)
    assert out["CC"] == pytest.approx(2.0)
    assert "DD" not in out
    assert result["duplicate_groups_aggregated"] == 1
    assert result["duplicate_conflicting_groups"] == 1
    assert result["duplicate_conflicting_rows_removed"] == 2


# --------------------------------------------------------------------------- #
# curate_sequence_dataset (real dedup/normalization, mocked artifact write)
# --------------------------------------------------------------------------- #
def test_curate_sequence_dataset(tmp_path, monkeypatch):
    csv_path = tmp_path / "raw.csv"
    pd.DataFrame(
        {
            "sequence": ["ACDE", "acde", "GGGG", "JOJO", "KKKK"],
            "activity": [1.0, 1.4, 2.0, 3.0, None],
        }
    ).to_csv(csv_path, index=False)

    saved = {}
    monkeypatch.setattr(
        sqt,
        "_save_table_artifact",
        lambda filename, df, session_state=None: saved.update({"df": df.copy(), "file": filename})
        or {"artifact_path": f"s3://b/{filename}", "artifact_rel_path": f"r/{filename}"},
    )

    toolkit = StructureQSARToolkit()
    summary = toolkit.curate_sequence_dataset(
        str(csv_path),
        duplicate_conflict_threshold=1.0,
        session_state={},
    )

    assert summary["sequence_column"] == "sequence"
    assert summary["id_column"] == STRUCTURE_ID_COLUMN
    assert summary["target_columns"] == ["activity"]
    assert summary["rows_in"] == 5
    # ACDE (dup, mean 1.2) + GGGG kept; JOJO invalid (J,O) dropped; KKKK missing target dropped.
    assert summary["rows_out"] == 2
    assert summary["invalid_sequences_dropped"] == 1
    assert summary["missing_target_rows_dropped"] == 1

    labels = saved["df"]
    assert list(labels.columns)[:2] == [STRUCTURE_ID_COLUMN, "sequence"]
    row = labels.set_index("sequence").loc["ACDE"]
    assert row["activity"] == pytest.approx(1.2)
    assert set(labels[STRUCTURE_ID_COLUMN]) == {"seq_0001", "seq_0002"}


def test_curate_sequence_dataset_missing_sequence_column(tmp_path):
    csv_path = tmp_path / "raw.csv"
    pd.DataFrame({"foo": ["ACDE"], "activity": [1.0]}).to_csv(csv_path, index=False)
    toolkit = StructureQSARToolkit()
    with pytest.raises(StructureQSARError):
        toolkit.curate_sequence_dataset(str(csv_path), session_state={})


# --------------------------------------------------------------------------- #
# prepare_structure_qsar_dataset (mocked fold / featurize / merge)
# --------------------------------------------------------------------------- #
class _FakePredictionToolkit:
    def __init__(self, records):
        self._records = records

    def __call__(self):
        return self

    def predict_structures(self, sequences, return_format="list", agent=None, session_state=None):
        return self._records


class _FakeFeatureToolkit:
    def __init__(self, summary):
        self._summary = summary

    def __call__(self):
        return self

    def featurize_structures(
        self,
        structures,
        structure_ids,
        feature_prefix="desc3d_",
        return_format="summary",
        agent=None,
        session_state=None,
    ):
        return self._summary


def _install_orchestration_mocks(monkeypatch, *, feature_df, predictions):
    monkeypatch.setattr(sqt, "StructurePredictionToolkit", _FakePredictionToolkit(predictions))
    monkeypatch.setattr(
        sqt,
        "StructureFeatureToolkit",
        _FakeFeatureToolkit({"features_table_path": "feat.csv"}),
    )
    monkeypatch.setattr(
        sqt,
        "_save_table_artifact",
        lambda filename, df, session_state=None: {
            "artifact_path": f"s3://b/{filename}",
            "artifact_rel_path": f"r/{filename}",
        },
    )


def test_prepare_structure_qsar_dataset(monkeypatch):
    labels = pd.DataFrame(
        {
            STRUCTURE_ID_COLUMN: ["seq_0001", "seq_0002", "seq_0003"],
            "sequence": ["AAAA", "CCCC", "DDDD"],
            "activity": [1.0, 2.0, 3.0],
        }
    )
    feature_df = pd.DataFrame(
        {
            STRUCTURE_ID_COLUMN: ["seq_0001", "seq_0002"],
            "desc3d_sasa": [10.0, 20.0],
            "desc3d_rg": [5.0, 6.0],
        }
    )

    def fake_load(path):
        return feature_df.copy() if path == "feat.csv" else labels.copy()

    monkeypatch.setattr(sqt, "_load_dataset", fake_load)
    _install_orchestration_mocks(
        monkeypatch,
        feature_df=feature_df,
        predictions=[
            {"valid": True, "artifact_rel_path": "s1.pdb"},
            {"valid": True, "artifact_rel_path": "s2.pdb"},
            {"valid": False, "error": "too long"},
        ],
    )

    captured = {}

    class _FakeMolFeat:
        def build_tabular_qsar_dataset(
            self, base_csv, feature_csvs, join_on, canonicalize_smiles_join
        ):
            captured.update(
                {
                    "join_on": join_on,
                    "canon": canonicalize_smiles_join,
                    "feature_csvs": feature_csvs,
                }
            )
            return {"output_csv": "train.csv"}

    monkeypatch.setattr(
        "cs_copilot.tools.features.molecular_feature_toolkit.MolecularFeatureToolkit",
        _FakeMolFeat,
    )

    toolkit = StructureQSARToolkit()
    result = toolkit.prepare_structure_qsar_dataset("labels.csv", session_state={})

    assert result["train_csv"] == "train.csv"
    assert result["id_column"] == STRUCTURE_ID_COLUMN
    assert result["smiles_column"] == STRUCTURE_ID_COLUMN
    assert result["feature_columns"] == ["desc3d_sasa", "desc3d_rg"]
    assert result["target_columns"] == ["activity"]
    assert result["n_structures"] == 2
    assert result["n_failed"] == 1
    assert result["recommended_backends"] == ["lightgbm", "tabicl"]
    assert result["recommended_split_family"] == "random"
    # Merge must be a strict id join, not a SMILES canonicalization.
    assert captured["join_on"] == [STRUCTURE_ID_COLUMN]
    assert captured["canon"] is False


def test_prepare_structure_qsar_dataset_all_fail(monkeypatch):
    labels = pd.DataFrame(
        {STRUCTURE_ID_COLUMN: ["seq_0001"], "sequence": ["AAAA"], "activity": [1.0]}
    )
    monkeypatch.setattr(sqt, "_load_dataset", lambda path: labels.copy())
    _install_orchestration_mocks(
        monkeypatch,
        feature_df=labels,
        predictions=[{"valid": False, "error": "fold failed"}],
    )
    toolkit = StructureQSARToolkit()
    with pytest.raises(StructureQSARError):
        toolkit.prepare_structure_qsar_dataset("labels.csv", session_state={})


def test_predict_sequences(monkeypatch):
    feature_df = pd.DataFrame(
        {
            STRUCTURE_ID_COLUMN: ["seq_0001", "seq_0002"],
            "desc3d_sasa": [10.0, 20.0],
        }
    )
    monkeypatch.setattr(sqt, "_load_dataset", lambda path: feature_df.copy())
    _install_orchestration_mocks(
        monkeypatch,
        feature_df=feature_df,
        predictions=[
            {"valid": True, "artifact_rel_path": "s1.pdb"},
            {"valid": True, "artifact_rel_path": "s2.pdb"},
        ],
    )

    toolkit = StructureQSARToolkit()
    result = toolkit.predict_sequences(["AAAA", "CCCC"], session_state={})

    assert result["inference_csv"].endswith("sequence_inference.csv")
    assert result["id_column"] == STRUCTURE_ID_COLUMN
    assert result["feature_columns"] == ["desc3d_sasa"]
    assert result["n_structures"] == 2
    assert result["n_failed"] == 0
    assert result["sequence_map"] == {"seq_0001": "AAAA", "seq_0002": "CCCC"}


# --------------------------------------------------------------------------- #
# Training guardrails
# --------------------------------------------------------------------------- #
def test_force_random_split_strategy():
    from cs_copilot.tools.prediction.qsar_training_toolkit import _force_random_split_strategy

    assert _force_random_split_strategy(None) == (
        {"type": "holdout", "split_family": "random"},
        True,
    )
    coerced, changed = _force_random_split_strategy({"type": "holdout", "split_family": "scaffold"})
    assert coerced["split_family"] == "random" and changed is True
    coerced, changed = _force_random_split_strategy({"type": "holdout", "split_family": "random"})
    assert coerced["split_family"] == "random" and changed is False


def test_has_smiles_signal(tmp_path):
    from cs_copilot.tools.prediction.qsar_training_toolkit import _has_smiles_signal

    smiles_csv = tmp_path / "mol.csv"
    pd.DataFrame({"smiles": ["CCO", "c1ccccc1"], "y": [1.0, 2.0]}).to_csv(smiles_csv, index=False)
    assert _has_smiles_signal(str(smiles_csv), "smiles") is True

    struct_csv = tmp_path / "struct.csv"
    pd.DataFrame({"structure_id": ["seq_0001", "seq_0002"], "desc3d_sasa": [1.0, 2.0]}).to_csv(
        struct_csv, index=False
    )
    assert _has_smiles_signal(str(struct_csv), "structure_id") is False
    # Missing column -> treated as no molecule signal (not a molecule dataset).
    assert _has_smiles_signal(str(struct_csv), "nope") is False


def test_infer_precomputed_feature_columns(tmp_path):
    from cs_copilot.tools.prediction.training_orchestration import infer_precomputed_feature_columns

    csv_path = tmp_path / "nanobody.csv"
    pd.DataFrame(
        {
            "SeqID": ["nb1", "nb2"],
            "HIC_RT_min": [1.0, 2.0],
            "desc1d_length": [120, 118],
            "desc1d_charge": [0.1, 0.2],
            "sequence": ["EVQL", "EVQL"],
        }
    ).to_csv(csv_path, index=False)

    feature_columns = infer_precomputed_feature_columns(
        str(csv_path),
        id_column="SeqID",
        target_columns=["HIC_RT_min"],
    )
    assert feature_columns == ["desc1d_length", "desc1d_charge"]


def test_build_applicability_domain_skips_non_smiles_dataset(tmp_path):
    from cs_copilot.tools.prediction.backend import PredictionTaskSpec
    from cs_copilot.tools.prediction.training_orchestration import (
        build_applicability_domain_for_training,
    )

    csv_path = tmp_path / "struct.csv"
    pd.DataFrame(
        {
            "SeqID": ["nb1", "nb2", "nb3"],
            "desc1d_length": [120, 118, 119],
            "HIC_RT_min": [1.0, 2.0, 1.5],
        }
    ).to_csv(csv_path, index=False)
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    (output_dir / "splits.json").write_text('[{"train": [0, 1, 2]}]')

    summary = build_applicability_domain_for_training(
        train_csv=str(csv_path),
        primary_run={"splits_path": str(output_dir / "splits.json")},
        primary_output_dir=output_dir,
        task=PredictionTaskSpec(
            task_type="regression",
            smiles_columns=["SeqID"],
            target_columns=["HIC_RT_min"],
        ),
    )
    assert summary.get("skipped") is True
    assert "Applicability domain skipped" in summary.get("reason", "")


def test_prepare_training_dataset_preserves_sequence_ids(tmp_path):
    from cs_copilot.tools.prediction.qsar_training_toolkit import QSARTrainingToolkit

    csv_path = tmp_path / "nanobody.csv"
    pd.DataFrame(
        {
            "SeqID": ["nb1", "nb2"],
            "HIC_RT_min": [1.0, 2.0],
            "desc1d_length": [120, 118],
        }
    ).to_csv(csv_path, index=False)

    summary = QSARTrainingToolkit().prepare_training_dataset(
        str(csv_path),
        smiles_column="SeqID",
        target_columns=["HIC_RT_min"],
        output_csv=str(tmp_path / "prepared.csv"),
    )
    assert summary["molecule_dataset"] is False
    assert summary["id_column"] == "SeqID"
    prepared = pd.read_csv(tmp_path / "prepared.csv")
    assert list(prepared.columns) == ["SeqID", "HIC_RT_min"]
    assert prepared["SeqID"].tolist() == ["nb1", "nb2"]


# --------------------------------------------------------------------------- #
# Inference skip-SMILES detection
# --------------------------------------------------------------------------- #
class _FakeRecord:
    def __init__(self, inference_profile):
        self.inference_profile = inference_profile


def test_precomputed_feature_model_detection():
    from cs_copilot.tools.prediction.prediction_inference_toolkit import (
        PredictionInferenceToolkit,
    )

    precomputed = _FakeRecord(
        {"representation_name": "precomputed_tabular", "feature_columns": ["desc3d_sasa"]}
    )
    molecule = _FakeRecord({"representation_name": "morgan_only", "feature_columns": ["fp_0"]})

    assert PredictionInferenceToolkit._is_precomputed_feature_model(precomputed) is True
    assert PredictionInferenceToolkit._is_precomputed_feature_model(molecule) is False
    assert PredictionInferenceToolkit._model_feature_columns(precomputed) == ["desc3d_sasa"]
    assert PredictionInferenceToolkit._model_feature_columns(_FakeRecord({})) == []
