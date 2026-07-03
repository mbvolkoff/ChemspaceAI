from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cs_copilot.tools.prediction.qsar_training_toolkit import QSARTrainingToolkit


def _fake_train_result(
    tmp_path: Path, *, backend_name: str, representation_name: str, validation_protocol: str
):
    model_path = tmp_path / backend_name / representation_name / "model_0" / "best.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text("fake-model")
    return {
        "model_path": str(model_path),
        "best_model_path": str(model_path),
        "backend_name": backend_name,
        "representation_name": representation_name,
        "validation_protocol": validation_protocol,
        "candidate_train_csv": str(tmp_path / f"{representation_name}.csv"),
        "feature_columns": [f"feature_{index:04d}" for index in range(64)],
        "feature_preparation": {
            "representation_name": representation_name,
            "feature_cache_key": f"cache-{representation_name}",
            "feature_cache_status": "generated",
            "cache_hits": 0,
            "cache_misses": 2,
            "durations": {"total_duration_seconds": 0.1, "steps": []},
        },
        "feature_preparation_durations": {"total_duration_seconds": 0.1, "steps": []},
        "validation_assessment": {
            "hardest_split": "scaffold",
            "aggregated_split_metrics": {
                "random": {"r2": 0.5},
                "scaffold": {"r2": 0.4},
            },
        },
        "recommended_registry_payload": {
            "backend_name": backend_name,
            "model_path": str(model_path),
            "inference_profile": {"representation_name": representation_name},
        },
    }


def _fake_repeated_train_result(tmp_path: Path, *, backend_name: str, representation_name: str):
    split_results = []
    for index, seed in enumerate([101, 202, 303], start=1):
        model_path = (
            tmp_path
            / backend_name
            / representation_name
            / f"random_repeat_{index}_split"
            / "model_0"
            / "best.pkl"
        )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_text("fake-model")
        split_results.append(
            {
                "model_path": str(model_path),
                "best_model_path": str(model_path),
                "metrics": {"test": {"r2": 0.5 + index / 100}},
                "strategy_label": f"random_repeat_{index}",
                "strategy": "random",
                "strategy_family": "random",
                "seed": seed,
            }
        )
    result = dict(split_results[0])
    result.update(
        {
            "backend_name": backend_name,
            "representation_name": representation_name,
            "validation_protocol": "repeated_random_holdout",
            "split_results": split_results,
            "baseline_split_results": split_results,
        }
    )
    return result


def _fake_cv_train_result(tmp_path: Path, *, backend_name: str, representation_name: str):
    final_model_path = (
        tmp_path / backend_name / representation_name / "final_refit" / "model_0" / "best.pkl"
    )
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    final_model_path.write_text("fake-final-model")
    split_results = []
    for fold in range(1, 4):
        model_path = (
            tmp_path
            / backend_name
            / representation_name
            / f"cv_repeat_1_fold_{fold}"
            / "model_0"
            / "best.pkl"
        )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_text("fake-fold-model")
        split_results.append(
            {
                "model_path": str(model_path),
                "best_model_path": str(model_path),
                "metrics": {"test": {"r2": 0.5 + fold / 100}},
                "strategy_label": f"cv_repeat_1_fold_{fold}",
                "strategy": f"cv_repeat_1_fold_{fold}",
                "strategy_family": "cross_validation",
                "seed": 123,
            }
        )
    return {
        "model_path": str(final_model_path),
        "best_model_path": str(final_model_path),
        "backend_name": backend_name,
        "representation_name": representation_name,
        "validation_protocol": "cross_validation",
        "validation_strategy_type": "cross_validation",
        "split_results": split_results,
        "cross_validation": {
            "summary": {
                "n_repeats": 1,
                "n_folds": 3,
                "metrics": {"rmse": {"mean": 0.7, "std": 0.01}},
            }
        },
        "final_refit_result": {
            "model_path": str(final_model_path),
            "best_model_path": str(final_model_path),
            "strategy_label": "final_refit",
        },
    }


def test_standard_qsar_tabular_training_runs_modern_representation_campaign(tmp_path, monkeypatch):
    toolkit = QSARTrainingToolkit()
    called_representations: list[str] = []

    def fake_prepare(**kwargs):
        called_representations.append(kwargs["representation_name"])
        return {
            "train_csv": str(tmp_path / f"{kwargs['representation_name']}.csv"),
            "feature_columns": [f"feature_{index:04d}" for index in range(64)],
            "feature_preparation": {
                "representation_name": kwargs["representation_name"],
                "feature_cache_key": f"cache-{kwargs['representation_name']}",
                "feature_cache_status": "generated",
                "cache_hits": 0,
                "cache_misses": 2,
                "durations": {"total_duration_seconds": 0.1, "steps": []},
            },
        }

    def fake_lightgbm_train(**kwargs):
        return _fake_train_result(
            tmp_path,
            backend_name="lightgbm",
            representation_name=called_representations[-1],
            validation_protocol=kwargs["validation_protocol"],
        )

    monkeypatch.setattr(toolkit, "_prepare_tabular_training_dataset", fake_prepare)
    monkeypatch.setattr(toolkit.lightgbm_toolkit, "train_lightgbm_model", fake_lightgbm_train)

    result = toolkit.train_qsar_model(
        train_csv=str(tmp_path / "train.csv"),
        backend_name="lightgbm",
        task_type="regression",
        output_dir=str(tmp_path / "out"),
        target_columns=["Y"],
        validation_protocol="standard_qsar",
    )

    assert result["campaign_started"] is True
    assert result["representations"] == [
        "rdkit_all",
        "morgan_only",
        "morgan_count_only",
    ]
    assert called_representations == result["representations"]
    assert len(result["recommended_registry_payloads"]) == 3
    assert result["persistence_plan"]["persist_all_candidates"] is True
    assert result["persistence_plan"]["candidate_count"] == 3
    assert len(result["candidate_registry_payloads"]) == 3
    assert all(
        item["registry_payload"].get("model_id") for item in result["candidate_registry_payloads"]
    )
    assert result["campaign_duration_seconds"] >= 0
    assert "feature_columns" not in result
    assert result["feature_columns_count"] == 64
    assert result["feature_columns_omitted_count"] == 44
    assert "feature_columns" not in result["candidate_results"][0]
    assert result["candidate_results"][0]["feature_columns_count"] == 64
    assert "feature_preparation_duration_seconds" in result["candidate_results"][0]
    assert "training_duration_seconds" in result["candidate_results"][0]
    first_payload_profile = result["recommended_registry_payloads"][0]["inference_profile"]
    assert "feature_columns" not in first_payload_profile
    assert first_payload_profile["feature_columns_count"] == 64


def test_explicit_combined_representation_does_not_start_campaign(tmp_path, monkeypatch):
    toolkit = QSARTrainingToolkit()
    captured = {}

    def fake_prepare(**kwargs):
        captured.update(kwargs)
        return {
            "train_csv": str(tmp_path / "combined.csv"),
            "feature_columns": [f"feature_{index:04d}" for index in range(64)],
            "feature_preparation": {
                "representation_name": kwargs["representation_name"],
                "durations": {"total_duration_seconds": 0.1, "steps": []},
            },
        }

    def fake_lightgbm_train(**kwargs):
        return _fake_train_result(
            tmp_path,
            backend_name="lightgbm",
            representation_name=captured["representation_name"],
            validation_protocol=kwargs["validation_protocol"],
        )

    monkeypatch.setattr(toolkit, "_prepare_tabular_training_dataset", fake_prepare)
    monkeypatch.setattr(toolkit.lightgbm_toolkit, "train_lightgbm_model", fake_lightgbm_train)

    result = toolkit.train_qsar_model(
        train_csv=str(tmp_path / "train.csv"),
        backend_name="lightgbm",
        task_type="regression",
        output_dir=str(tmp_path / "out"),
        target_columns=["Y"],
        validation_protocol="standard_qsar",
        representation_name="morgan_binary_count_rdkit_all",
    )

    assert "campaign_started" not in result
    assert captured["representation_name"] == "morgan_binary_count_rdkit_all"
    assert result["representation_name"] == "morgan_binary_count_rdkit_all"
    assert result["recommended_registry_payload"]["model_id"]


def test_inferred_morgan_only_standard_qsar_still_runs_tabular_pack(tmp_path, monkeypatch):
    toolkit = QSARTrainingToolkit()
    called_representations: list[str] = []

    def fake_prepare(**kwargs):
        called_representations.append(kwargs["representation_name"])
        return {
            "train_csv": str(tmp_path / f"{kwargs['representation_name']}.csv"),
            "feature_columns": [f"feature_{index:04d}" for index in range(64)],
            "feature_preparation": {
                "representation_name": kwargs["representation_name"],
                "durations": {"total_duration_seconds": 0.1, "steps": []},
            },
        }

    def fake_lightgbm_train(**kwargs):
        return _fake_train_result(
            tmp_path,
            backend_name="lightgbm",
            representation_name=called_representations[-1],
            validation_protocol=kwargs["validation_protocol"],
        )

    monkeypatch.setattr(toolkit, "_prepare_tabular_training_dataset", fake_prepare)
    monkeypatch.setattr(toolkit.lightgbm_toolkit, "train_lightgbm_model", fake_lightgbm_train)

    result = toolkit.train_lightgbm_model(
        train_csv=str(tmp_path / "train.csv"),
        task_type="regression",
        output_dir=str(tmp_path / "out"),
        target_columns=["Y"],
        validation_protocol="standard_qsar",
        representation_name="morgan_only",
    )

    assert result["campaign_started"] is True
    assert called_representations == ["rdkit_all", "morgan_only", "morgan_count_only"]


def test_explicit_morgan_only_standard_qsar_keeps_single_representation(tmp_path, monkeypatch):
    toolkit = QSARTrainingToolkit()
    captured = {}

    def fake_prepare(**kwargs):
        captured.update(kwargs)
        return {
            "train_csv": str(tmp_path / "morgan.csv"),
            "feature_columns": [f"feature_{index:04d}" for index in range(64)],
            "feature_preparation": {
                "representation_name": kwargs["representation_name"],
                "durations": {"total_duration_seconds": 0.1, "steps": []},
            },
        }

    def fake_lightgbm_train(**kwargs):
        return _fake_train_result(
            tmp_path,
            backend_name="lightgbm",
            representation_name=captured["representation_name"],
            validation_protocol=kwargs["validation_protocol"],
        )

    monkeypatch.setattr(toolkit, "_prepare_tabular_training_dataset", fake_prepare)
    monkeypatch.setattr(toolkit.lightgbm_toolkit, "train_lightgbm_model", fake_lightgbm_train)

    result = toolkit.train_lightgbm_model(
        train_csv=str(tmp_path / "train.csv"),
        task_type="regression",
        output_dir=str(tmp_path / "out"),
        target_columns=["Y"],
        validation_protocol="standard_qsar",
        representation_name="morgan_only",
        explicit_representation=True,
    )

    assert "campaign_started" not in result
    assert captured["representation_name"] == "morgan_only"
    assert result["representation_name"] == "morgan_only"


def test_sequence_descriptor_csv_trains_as_precomputed_tabular_without_molecular_features(
    tmp_path, monkeypatch
):
    toolkit = QSARTrainingToolkit()
    train_csv = tmp_path / "d1_1d_qsar_train.csv"
    pd.DataFrame(
        {
            "sequence_id": [f"seq_{index:02d}" for index in range(12)],
            "sequence": ["EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYA" for _ in range(12)],
            "HIC_RT_min": [float(index) / 10.0 for index in range(12)],
            "desc1d_length": [120 + index for index in range(12)],
            "desc1d_charge": [float(index % 3) for index in range(12)],
            "batch": ["A"] * 12,
        }
    ).to_csv(train_csv, index=False)

    captured: dict[str, object] = {}

    def fail_prepare(**kwargs):
        raise AssertionError("Molecular Morgan/RDKit feature preparation should not run.")

    def fake_lightgbm_train(**kwargs):
        captured.update(kwargs)
        return _fake_train_result(
            tmp_path,
            backend_name="lightgbm",
            representation_name="precomputed_tabular",
            validation_protocol=kwargs["validation_protocol"],
        )

    monkeypatch.setattr(toolkit, "_prepare_tabular_training_dataset", fail_prepare)
    monkeypatch.setattr(toolkit.lightgbm_toolkit, "train_lightgbm_model", fake_lightgbm_train)

    result = toolkit.train_qsar_model(
        train_csv=str(train_csv),
        backend_name="lightgbm",
        task_type="regression",
        output_dir=str(tmp_path / "out"),
        smiles_column="sequence_id",
        target_columns=["HIC_RT_min"],
        validation_protocol="standard_qsar",
        representation_name="morgan_only",
    )

    assert captured["train_csv"] == str(train_csv)
    assert captured["smiles_column"] == "sequence_id"
    assert captured["feature_columns"] == ["desc1d_length", "desc1d_charge"]
    assert captured["validation_strategy"] == {"type": "holdout", "split_family": "random"}
    assert captured["extra_args"]["skip_molecule_applicability_domain"] is True
    assert captured["extra_args"]["id_column"] == "sequence_id"
    assert result["representation_name"] == "precomputed_tabular"
    assert result["feature_preparation"]["mode"] == "precomputed_tabular_features"
    assert result["feature_columns_count"] == 2
    assert result["structure_guardrails"]["no_smiles_signal"] is True
    assert result["structure_guardrails"]["requested_representation_name"] == "morgan_only"


def test_chemprop_rejects_sequence_descriptor_csv_without_smiles(tmp_path):
    toolkit = QSARTrainingToolkit()
    train_csv = tmp_path / "sequence_train.csv"
    pd.DataFrame(
        {
            "sequence_id": ["seq_01", "seq_02"],
            "sequence": ["EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYA", "QVQLQESGGGLVQAGGSLRLSCAAS"],
            "HIC_RT_min": [1.0, 2.0],
            "desc1d_length": [120, 118],
        }
    ).to_csv(train_csv, index=False)

    with pytest.raises(ValueError, match="Chemprop requires a column containing parseable SMILES"):
        toolkit.train_qsar_model(
            train_csv=str(train_csv),
            backend_name="chemprop",
            task_type="regression",
            output_dir=str(tmp_path / "out"),
            smiles_column="sequence_id",
            target_columns=["HIC_RT_min"],
        )


def test_repeated_holdout_single_representation_returns_registry_payload_for_each_split(
    tmp_path, monkeypatch
):
    toolkit = QSARTrainingToolkit()

    monkeypatch.setattr(
        toolkit,
        "_prepare_tabular_training_dataset",
        lambda **kwargs: {
            "train_csv": str(tmp_path / "morgan.csv"),
            "feature_columns": ["feature_a", "feature_b"],
            "feature_preparation": {
                "representation_name": kwargs["representation_name"],
                "input_csv": str(tmp_path / "train.csv"),
                "feature_csvs": [str(tmp_path / "morgan_features.csv")],
                "durations": {"total_duration_seconds": 0.1, "steps": []},
            },
        },
    )
    monkeypatch.setattr(
        toolkit.lightgbm_toolkit,
        "train_lightgbm_model",
        lambda **kwargs: _fake_repeated_train_result(
            tmp_path,
            backend_name="lightgbm",
            representation_name="morgan_only",
        ),
    )

    result = toolkit.train_qsar_model(
        train_csv=str(tmp_path / "train.csv"),
        backend_name="lightgbm",
        task_type="regression",
        output_dir=str(tmp_path / "out"),
        target_columns=["Y"],
        validation_strategy={
            "type": "repeated_holdout",
            "split_family": "random",
            "n_repeats": 3,
            "split_sizes": [0.7, 0.15, 0.15],
        },
        representation_name="morgan_only",
    )

    assert result["persistence_plan"]["persist_all_candidates"] is True
    assert result["persistence_plan"]["candidate_count"] == 3
    assert len(result["candidate_registry_payloads"]) == 3
    assert "baseline_split_results" not in result
    assert "feature_csvs" not in result["feature_preparation"]
    assert "input_csv" not in result["feature_preparation"]
    assert [item["split_label"] for item in result["candidate_registry_payloads"]] == [
        "random_repeat_1",
        "random_repeat_2",
        "random_repeat_3",
    ]
    assert (
        len(
            {item["registry_payload"]["model_id"] for item in result["candidate_registry_payloads"]}
        )
        == 3
    )


def test_cross_validation_single_representation_catalogs_only_final_refit(tmp_path, monkeypatch):
    toolkit = QSARTrainingToolkit()

    monkeypatch.setattr(
        toolkit,
        "_prepare_tabular_training_dataset",
        lambda **kwargs: {
            "train_csv": str(tmp_path / "morgan_count.csv"),
            "feature_columns": ["feature_a", "feature_b"],
            "feature_preparation": {
                "representation_name": kwargs["representation_name"],
                "durations": {"total_duration_seconds": 0.1, "steps": []},
            },
        },
    )
    monkeypatch.setattr(
        toolkit.lightgbm_toolkit,
        "train_lightgbm_model",
        lambda **kwargs: _fake_cv_train_result(
            tmp_path,
            backend_name="lightgbm",
            representation_name="morgan_count_only",
        ),
    )

    result = toolkit.train_qsar_model(
        train_csv=str(tmp_path / "train.csv"),
        backend_name="lightgbm",
        task_type="regression",
        output_dir=str(tmp_path / "out"),
        target_columns=["Y"],
        validation_strategy={
            "type": "cross_validation",
            "split_family": "random",
            "n_folds": 3,
            "n_repeats": 1,
        },
        representation_name="morgan_count_only",
    )

    assert "candidate_registry_payloads" not in result
    assert "persistence_plan" not in result
    assert result["recommended_registry_payload"]["model_path"].endswith(
        "final_refit/model_0/best.pkl"
    )
    assert "cross_validation" in result["recommended_registry_payload"]["known_metrics"]


def test_fast_local_tabular_training_uses_rdkit_all_single_candidate(tmp_path, monkeypatch):
    toolkit = QSARTrainingToolkit()
    captured = {}

    def fake_prepare(**kwargs):
        captured.update(kwargs)
        return {
            "train_csv": str(tmp_path / "rdkit_all.csv"),
            "feature_columns": [f"feature_{index:04d}" for index in range(64)],
            "feature_preparation": {
                "representation_name": kwargs["representation_name"],
                "durations": {"total_duration_seconds": 0.1, "steps": []},
            },
        }

    def fake_tabicl_train(**kwargs):
        return _fake_train_result(
            tmp_path,
            backend_name="tabicl",
            representation_name=captured["representation_name"],
            validation_protocol=kwargs["validation_protocol"],
        )

    monkeypatch.setattr(toolkit, "_prepare_tabular_training_dataset", fake_prepare)
    monkeypatch.setattr(toolkit.tabicl_toolkit, "train_tabicl_model", fake_tabicl_train)

    result = toolkit.train_qsar_model(
        train_csv=str(tmp_path / "train.csv"),
        backend_name="tabicl",
        task_type="regression",
        output_dir=str(tmp_path / "out"),
        target_columns=["Y"],
        validation_protocol="fast_local",
    )

    assert "campaign_started" not in result
    assert captured["representation_name"] == "rdkit_all"
    assert result["representation_name"] == "rdkit_all"
    assert "feature_columns" not in result
    assert result["feature_columns_count"] == 64
    assert result["recommended_registry_payload"]["model_id"]
    assert "feature_columns" not in result["recommended_registry_payload"]["inference_profile"]
