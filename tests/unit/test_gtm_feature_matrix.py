"""Unit tests for the precomputed feature-matrix GTM path (desc1d sequences)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cs_copilot.tools.chemography import gtm_operations
from cs_copilot.tools.chemography.gtm import GTMError, GTMToolkit


def _matrix_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sequence_id": [1, 2, 3],
            "sequence": ["EVQL", "QVQL", "EVKL"],
            "dataset": ["predict", "predict", "predict"],
            "desc1d_hydrophobicity": [0.11, 0.22, 0.33],
            "desc1d_charge": [-1.0, 0.0, 2.0],
        }
    )


# ---------------------------------------------------------------------------
# select_feature_columns
# ---------------------------------------------------------------------------


def test_select_feature_columns_prefers_prefix_and_excludes_identifiers():
    cols = gtm_operations.select_feature_columns(_matrix_df())
    # Only the desc1d_ columns are descriptors; the numeric sequence_id is not.
    assert cols == ["desc1d_hydrophobicity", "desc1d_charge"]
    assert "sequence_id" not in cols


def test_select_feature_columns_honors_explicit_columns():
    cols = gtm_operations.select_feature_columns(_matrix_df(), feature_columns=["desc1d_charge"])
    assert cols == ["desc1d_charge"]


def test_select_feature_columns_rejects_missing_explicit_columns():
    with pytest.raises(ValueError, match="not found"):
        gtm_operations.select_feature_columns(_matrix_df(), feature_columns=["desc1d_missing"])


def test_select_feature_columns_falls_back_to_numeric_minus_metadata():
    # No desc1d_ columns present -> fall back to numeric columns, minus the
    # sequence_id identifier, so only genuine features remain.
    df = pd.DataFrame(
        {"sequence_id": [1, 2], "dataset": ["predict", "predict"], "feat_a": [0.1, 0.2]}
    )
    cols = gtm_operations.select_feature_columns(df)
    assert cols == ["feat_a"]


def test_select_feature_columns_raises_when_no_numeric_features():
    df = pd.DataFrame({"sequence_id": ["a", "b"], "sequence": ["EVQL", "QVQL"]})
    with pytest.raises(ValueError, match="No numeric feature columns"):
        gtm_operations.select_feature_columns(df, feature_prefix=None)


# ---------------------------------------------------------------------------
# clean_feature_matrix
# ---------------------------------------------------------------------------


def test_clean_feature_matrix_drops_constant_and_all_nan_columns():
    df = pd.DataFrame(
        {
            "desc1d_var": [0.1, 0.2, 0.3],
            "desc1d_const": [1.0, 1.0, 1.0],  # zero variance -> NaN under scaling
            "desc1d_empty": [np.nan, np.nan, np.nan],
        }
    )
    X, kept, n_imputed = gtm_operations.clean_feature_matrix(
        df, ["desc1d_var", "desc1d_const", "desc1d_empty"]
    )
    assert kept == ["desc1d_var"]
    assert X.shape == (3, 1)
    assert n_imputed == 0


def test_clean_feature_matrix_mean_imputes_residual_nans():
    df = pd.DataFrame({"desc1d_a": [1.0, np.nan, 3.0], "desc1d_b": [0.0, 1.0, 2.0]})
    X, kept, n_imputed = gtm_operations.clean_feature_matrix(df, ["desc1d_a", "desc1d_b"])
    assert set(kept) == {"desc1d_a", "desc1d_b"}
    assert n_imputed == 1
    assert not np.isnan(X).any()
    # NaN imputed with the column mean of the observed values (1.0, 3.0) -> 2.0.
    assert X[1, kept.index("desc1d_a")] == pytest.approx(2.0)


def test_clean_feature_matrix_raises_when_all_columns_unusable():
    df = pd.DataFrame({"desc1d_const": [1.0, 1.0], "desc1d_empty": [np.nan, np.nan]})
    with pytest.raises(ValueError, match="No usable descriptor columns"):
        gtm_operations.clean_feature_matrix(df, ["desc1d_const", "desc1d_empty"])


# ---------------------------------------------------------------------------
# GTMToolkit.gtm_from_feature_matrix
# ---------------------------------------------------------------------------


def test_gtm_from_feature_matrix_trains_on_descriptors_only(tmp_path, monkeypatch):
    csv_path = tmp_path / "matrix.csv"
    _matrix_df().to_csv(csv_path, index=False)

    captured = {}

    def fake_train(X, strategy="low"):
        captured["X"] = X
        captured["strategy"] = strategy
        return ("model", "scaler", 0.42)

    def fake_populate(X, gtm_model, scaler, sequences=None, source_df=None):
        captured["sequences"] = sequences
        captured["source_df"] = source_df
        return SimpleNamespace(source=[0, 1, 2])

    monkeypatch.setattr(gtm_operations, "train_latent_gtm", fake_train)
    monkeypatch.setattr(gtm_operations, "populate_gtm_data_from_latent_vectors", fake_populate)

    toolkit = GTMToolkit()
    agent = SimpleNamespace(session_state={})
    msg = toolkit.gtm_from_feature_matrix(
        str(csv_path), "seq_dataset", "seq_gtm", agent, strategy="low"
    )

    # Two desc1d descriptors, three sequences -> X is (3, 2); sequence_id excluded.
    assert captured["X"].shape == (3, 2)
    assert captured["strategy"] == "low"
    # Sequence column detected for point tooltips.
    assert captured["sequences"] == ["EVQL", "QVQL", "EVKL"]
    # Session wiring for downstream sampling/plotting.
    assert agent.session_state["seq_dataset"] is not None
    assert agent.session_state[gtm_operations.SESSION_LATENT_GTM_MODEL_KEY] == "model"
    assert agent.session_state[gtm_operations.SESSION_LATENT_GTM_SCALER_KEY] == "scaler"
    assert toolkit._gtm_data.source == [0, 1, 2]
    assert "Entropy: 0.4200" in msg


# ---------------------------------------------------------------------------
# GTMToolkit.save_feature_gtm_plot / render_feature_gtm_plot
# ---------------------------------------------------------------------------


def test_save_feature_gtm_plot_requires_trained_gtm():
    toolkit = GTMToolkit()
    toolkit._gtm_data = None
    with pytest.raises(GTMError, match="gtm_from_feature_matrix"):
        toolkit.save_feature_gtm_plot(SimpleNamespace(session_state={}))


# ---------------------------------------------------------------------------
# GTMToolkit.gtm_visualize_sequences (one-call entry point)
# ---------------------------------------------------------------------------


def _patch_seq_pipeline(monkeypatch):
    """Stub the desc1d featurizers and the heavy GTM/plot steps; record calls."""
    import cs_copilot.tools.features as features

    calls = {}

    def rec(name):
        def _fn(*args, **kwargs):
            calls[name] = {"args": args, "kwargs": kwargs}
            return {
                "output_csv": kwargs.get("output_csv"),
                "output_wide_csv": kwargs.get("output_wide_csv"),
            }

        return _fn

    for fn in (
        "desc1d_basic_sequence_features",
        "desc1d_extract_abnumber_cdrs",
        "desc1d_cdr_physchem_features",
        "desc1d_isidaseq_features",
    ):
        monkeypatch.setattr(features, fn, rec(fn))
    return calls


def test_gtm_visualize_sequences_basic_chains_with_relative_keys(monkeypatch):
    calls = _patch_seq_pipeline(monkeypatch)
    toolkit = GTMToolkit()
    seen = {}
    monkeypatch.setattr(
        toolkit,
        "gtm_from_feature_matrix",
        lambda matrix, ds, name, agent, **kw: seen.update(matrix=matrix, name=name) or "trained",
    )
    monkeypatch.setattr(
        toolkit, "save_feature_gtm_plot", lambda agent, **kw: seen.update(plot=kw) or "plotted"
    )
    monkeypatch.setattr(toolkit, "_default_sequence_color_by", lambda: "desc1d_sequence_length")

    msg = toolkit.gtm_visualize_sequences("in.csv", SimpleNamespace(session_state={}))

    # The featurizer is told to write a relative key, and that same key is forwarded
    # to the GTM step (no S3.path double-scoping).
    assert calls["desc1d_basic_sequence_features"]["kwargs"]["output_csv"] == seen["matrix"]
    assert seen["matrix"] == "features/sequence_gtm/basic_matrix.csv"
    assert seen["plot"]["color_by"] == "desc1d_sequence_length"
    assert "basic" in msg


def test_gtm_visualize_sequences_cdr_extracts_then_featurizes(monkeypatch):
    calls = _patch_seq_pipeline(monkeypatch)
    toolkit = GTMToolkit()
    monkeypatch.setattr(toolkit, "gtm_from_feature_matrix", lambda *a, **k: "trained")
    monkeypatch.setattr(toolkit, "save_feature_gtm_plot", lambda *a, **k: "plotted")

    toolkit.gtm_visualize_sequences(
        "in.csv", SimpleNamespace(session_state={}), descriptor_type="cdr"
    )

    cdr_wide = calls["desc1d_extract_abnumber_cdrs"]["kwargs"]["output_wide_csv"]
    # The CDR physchem step reads the wide table produced by the extraction step.
    assert calls["desc1d_cdr_physchem_features"]["args"][0] == cdr_wide


def test_gtm_visualize_sequences_rejects_unknown_descriptor(monkeypatch):
    _patch_seq_pipeline(monkeypatch)
    toolkit = GTMToolkit()
    with pytest.raises(GTMError, match="Unknown descriptor_type"):
        toolkit.gtm_visualize_sequences(
            "in.csv", SimpleNamespace(session_state={}), descriptor_type="bogus"
        )


def test_render_feature_gtm_plot_writes_artifacts(monkeypatch):
    import altair as alt

    # Patch the chart builders + IO so the test does not depend on the
    # ChemographyKit column contract or the heavy vl-convert PNG renderer.
    monkeypatch.setattr(
        gtm_operations, "altair_discrete_density_landscape", lambda *a, **k: alt.Chart()
    )
    monkeypatch.setattr(gtm_operations, "_altair_color_encoding_metadata", lambda *a, **k: {})
    monkeypatch.setattr(
        gtm_operations, "_build_projected_points_layer", lambda *a, **k: alt.Chart()
    )
    monkeypatch.setattr(gtm_operations, "_build_feature_points_layer", lambda *a, **k: alt.Chart())
    written = {}
    monkeypatch.setattr(
        gtm_operations,
        "_write_chart_outputs",
        lambda chart, html, png: written.update(html=html, png=png),
    )
    monkeypatch.setattr(
        gtm_operations,
        "_chemical_space_artifact_path",
        lambda filename, *folders, agent=None: f"s3://bucket/{filename}",
    )
    monkeypatch.setattr(gtm_operations, "_register_agent_figure", lambda *a, **k: "fig-1")

    gtm_data = SimpleNamespace(
        source=pd.DataFrame({"x": [1, 2], "y": [1, 2]}),
        source_mols=pd.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0], "desc1d_charge": [-1.0, 2.0]}),
        resps=np.zeros((2, 4)),
        df=pd.DataFrame({"desc1d_charge": [-1.0, 2.0]}),
    )

    msg = gtm_operations.render_feature_gtm_plot(
        gtm_data, title="Sequence feature GTM", color_by="desc1d_charge"
    )

    assert written["html"].endswith(".html")
    assert written["png"].endswith(".png")
    assert "colored by `desc1d_charge`" in msg


def test_render_feature_gtm_plot_requires_populated_data():
    with pytest.raises(ValueError, match="Train a matrix GTM first"):
        gtm_operations.render_feature_gtm_plot(
            SimpleNamespace(source=None, source_mols=None), title="x"
        )
