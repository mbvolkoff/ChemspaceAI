#!/usr/bin/env python
# coding: utf-8
"""Tests for the structure feature toolkit (PDB -> 3D descriptors)."""

import importlib.util

import pytest

import cs_copilot.tools as tools
import cs_copilot.tools.structure.structure_feature_toolkit as feature_module
from cs_copilot.mcp.tools_registry import all_specs
from cs_copilot.tools.structure.structure_feature_toolkit import (
    StructureFeatureError,
    StructureFeatureToolkit,
    _coerce_id_list,
    _looks_like_pdb_text,
)

_HAS_DEPS = importlib.util.find_spec("freesasa") is not None and (
    importlib.util.find_spec("biotite") is not None
)

# A tiny two-residue PDB used to exercise the loading / raw-text path.
_FAKE_PDB = (
    "HEADER    TEST\n"
    "ATOM      1  N   MET A   1      11.000  11.000  11.000  1.00 90.00           N\n"
    "ATOM      2  CA  MET A   1      12.000  12.000  12.000  1.00 80.00           C\n"
    "ATOM      3  CA  LYS A   2      13.000  13.000  13.000  1.00 60.00           C\n"
    "TER\n"
)


def test_public_export_and_toolkit_registration():
    assert tools.StructureFeatureToolkit is StructureFeatureToolkit
    assert issubclass(StructureFeatureError, Exception)
    toolkit = StructureFeatureToolkit()
    assert toolkit.name == "structure_features"
    assert "featurize_structures" in toolkit.functions


def test_mcp_spec_registered():
    names = [spec.mcp_name for spec in all_specs()]
    assert "featurize_structures" in names


def test_looks_like_pdb_text_discriminates_paths_from_text():
    assert _looks_like_pdb_text(_FAKE_PDB) is True
    assert _looks_like_pdb_text("workflows/w/04_structure_prediction/s/struct_001.pdb") is False
    assert _looks_like_pdb_text("/tmp/struct.pdb") is False


def test_coerce_id_list_pads_and_aligns():
    assert _coerce_id_list(None, 2) == [None, None]
    assert _coerce_id_list("a", 2) == ["a", None]
    assert _coerce_id_list(["a", "b", "c"], 2) == ["a", "b"]


def test_missing_source_flagged_without_aborting_batch(monkeypatch):
    """An unreadable path is flagged invalid; a good raw-PDB input still works."""

    # Stub out the heavy compute helpers so this runs without freesasa/biotite.
    monkeypatch.setattr(
        feature_module,
        "_compute_sasa",
        lambda pdb_text: {
            "summary": {"sasa_total_A2": 1234.5, "n_residues": 2},
            "residues": [{"chain": "A", "residue_number": 1, "sasa_total_A2": 10.0}],
        },
    )
    monkeypatch.setattr(feature_module, "_load_atom_array", lambda pdb_text: object())
    monkeypatch.setattr(feature_module, "_structure_shape", lambda atoms: {"n_atoms": 3})
    monkeypatch.setattr(
        feature_module, "_geometry_descriptors", lambda atoms: {"radius_of_gyration_A": 5.0}
    )
    monkeypatch.setattr(
        feature_module,
        "_secondary_structure_fractions",
        lambda atoms: {"helix_fraction": 1.0, "sheet_fraction": 0.0, "coil_fraction": 0.0},
    )
    monkeypatch.setattr(feature_module, "_contact_descriptors", lambda atoms: {"ca_contacts": 1})
    monkeypatch.setattr(feature_module, "_plddt_descriptors", lambda atoms: {"mean_plddt": 70.0})

    saved = {}
    monkeypatch.setattr(
        feature_module,
        "_save_csv_artifact",
        lambda filename, df, session_state=None: saved.setdefault("files", []).append(filename)
        or {
            "artifact_path": f"s3://bucket/{filename}",
            "artifact_rel_path": f"r/{filename}",
        },
    )

    toolkit = StructureFeatureToolkit()
    result = toolkit.featurize_structures([_FAKE_PDB, "does/not/exist.pdb"], return_format="list")

    assert len(result) == 2
    good, bad = result
    assert good["valid"] is True
    assert good["features"]["sasa_total_A2"] == 1234.5
    assert good["features"]["mean_plddt"] == 70.0
    assert good["residue_artifact_path"].endswith("struct_001_residues.csv")
    assert bad["valid"] is False and bad["error"]


def test_summary_reports_counts_and_table(monkeypatch):
    monkeypatch.setattr(
        feature_module,
        "_compute_sasa",
        lambda pdb_text: {"summary": {"sasa_total_A2": 100.0}, "residues": []},
    )
    monkeypatch.setattr(feature_module, "_load_atom_array", lambda pdb_text: object())
    monkeypatch.setattr(feature_module, "_structure_shape", lambda atoms: {"n_residues": 2})
    monkeypatch.setattr(feature_module, "_geometry_descriptors", lambda atoms: {})
    monkeypatch.setattr(feature_module, "_secondary_structure_fractions", lambda atoms: {})
    monkeypatch.setattr(feature_module, "_contact_descriptors", lambda atoms: {})
    monkeypatch.setattr(feature_module, "_plddt_descriptors", lambda atoms: {})

    saved_tables = {}
    monkeypatch.setattr(
        feature_module,
        "_save_csv_artifact",
        lambda filename, df, session_state=None: saved_tables.update({filename: df})
        or {"artifact_path": f"s3://b/{filename}", "artifact_rel_path": f"r/{filename}"},
    )

    toolkit = StructureFeatureToolkit()
    summary = toolkit.featurize_structures([_FAKE_PDB, "missing.pdb"], return_format="summary")

    assert summary["count_total"] == 2
    assert summary["count_valid"] == 1
    assert summary["count_failed"] == 1
    assert summary["features_table_path"].endswith("structure_features.csv")
    assert summary["feature_prefix"] == "desc3d_"
    assert summary["join_key"] == "structure_id"
    assert "structure_features.csv" in saved_tables
    assert "preview" in summary

    # Combined table matches the small-molecule convention: bare id join key +
    # prefix-namespaced numeric descriptor columns.
    columns = list(saved_tables["structure_features.csv"].columns)
    assert columns[0] == "structure_id"
    assert "desc3d_sasa_total_A2" in columns
    assert all(col == "structure_id" or col.startswith("desc3d_") for col in columns)


def test_feature_prefix_override(monkeypatch):
    """An empty feature_prefix yields bare descriptor columns."""
    monkeypatch.setattr(
        feature_module,
        "_compute_sasa",
        lambda pdb_text: {"summary": {"sasa_total_A2": 100.0}, "residues": []},
    )
    monkeypatch.setattr(feature_module, "_load_atom_array", lambda pdb_text: object())
    monkeypatch.setattr(feature_module, "_structure_shape", lambda atoms: {"n_residues": 2})
    monkeypatch.setattr(feature_module, "_geometry_descriptors", lambda atoms: {})
    monkeypatch.setattr(feature_module, "_secondary_structure_fractions", lambda atoms: {})
    monkeypatch.setattr(feature_module, "_contact_descriptors", lambda atoms: {})
    monkeypatch.setattr(feature_module, "_plddt_descriptors", lambda atoms: {})

    saved_tables = {}
    monkeypatch.setattr(
        feature_module,
        "_save_csv_artifact",
        lambda filename, df, session_state=None: saved_tables.update({filename: df})
        or {"artifact_path": f"s3://b/{filename}", "artifact_rel_path": f"r/{filename}"},
    )

    toolkit = StructureFeatureToolkit()
    toolkit.featurize_structures(_FAKE_PDB, feature_prefix="", return_format="summary")

    columns = list(saved_tables["structure_features.csv"].columns)
    assert "sasa_total_A2" in columns
    assert not any(col.startswith("desc3d_") for col in columns)


@pytest.mark.skipif(not _HAS_DEPS, reason="requires the 'structure' extra (freesasa, biotite)")
def test_real_featurization_on_fake_pdb(tmp_path, monkeypatch):
    """End-to-end with the real backends on a small synthetic helix PDB."""
    # A short poly-ALA stretch with roughly helical CA geometry.
    lines = ["HEADER    TEST"]
    for i in range(1, 13):
        z = i * 1.5
        lines.append(
            f"ATOM  {i:>5}  CA  ALA A{i:>4}    {5.0:8.3f}{5.0:8.3f}{z:8.3f}  1.00 88.00           C"
        )
    lines.append("TER")
    pdb_text = "\n".join(lines) + "\n"

    monkeypatch.setattr(
        feature_module,
        "_save_csv_artifact",
        lambda filename, df, session_state=None: {
            "artifact_path": str(tmp_path / filename),
            "artifact_rel_path": filename,
        },
    )

    toolkit = StructureFeatureToolkit()
    result = toolkit.featurize_structures(pdb_text, return_format="list")

    assert len(result) == 1
    record = result[0]
    assert record["valid"] is True, record.get("error")
    features = record["features"]
    assert features["n_residues"] == 12
    assert features["radius_of_gyration_A"] is not None
    # B-factors are all 88 -> mean pLDDT should reflect the 0-100 scale.
    assert features["mean_plddt"] == pytest.approx(88.0, abs=0.1)
