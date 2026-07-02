#!/usr/bin/env python
# coding: utf-8
"""Tests for the structure prediction toolkit (sequence -> 3D structure)."""

import pytest

import cs_copilot.tools as tools
import cs_copilot.tools.structure.structure_prediction_toolkit as structure_module
from cs_copilot.mcp.tools_registry import all_specs
from cs_copilot.tools.structure.structure_prediction_toolkit import (
    StructurePredictionError,
    StructurePredictionToolkit,
    _mean_plddt_from_pdb,
    _normalize_protein_sequence,
)

# Minimal PDB text with two CA atoms carrying pLDDT in the B-factor column.
_FAKE_PDB = (
    "ATOM      1  N   MET A   1      11.000  11.000  11.000  1.00 90.00           N\n"
    "ATOM      2  CA  MET A   1      12.000  12.000  12.000  1.00 80.00           C\n"
    "ATOM      3  CA  LYS A   2      13.000  13.000  13.000  1.00 60.00           C\n"
    "TER\n"
)


@pytest.fixture(autouse=True)
def _no_rate_limit_delay(monkeypatch):
    """Avoid real inter-call sleeps during batch tests."""
    monkeypatch.setattr(structure_module.time, "sleep", lambda *_: None)


def test_public_export_and_toolkit_registration():
    assert tools.StructurePredictionToolkit is StructurePredictionToolkit
    assert issubclass(StructurePredictionError, Exception)
    toolkit = StructurePredictionToolkit()
    assert toolkit.name == "structure_prediction"
    assert "predict_structures" in toolkit.functions


def test_mcp_spec_registered():
    names = [spec.mcp_name for spec in all_specs()]
    assert "predict_structures" in names


def test_normalize_handles_fasta_and_whitespace():
    assert _normalize_protein_sequence(">seq1\nMKT V\nAAL") == "MKTVAAL"
    assert _normalize_protein_sequence("m-k-t") == "MKT"
    assert _normalize_protein_sequence("   ") is None
    assert _normalize_protein_sequence(123) is None


def test_mean_plddt_reads_ca_bfactors():
    assert _mean_plddt_from_pdb(_FAKE_PDB) == 70.0
    assert _mean_plddt_from_pdb("no atoms here") is None


def test_mean_plddt_rescales_esmfold_0_to_1_scale():
    """esmatlas ESMFold stores pLDDT on a 0-1 scale; normalize to 0-100."""
    fractional_pdb = (
        "ATOM      1  CA  MET A   1      12.000  12.000  12.000  1.00  0.80           C\n"
        "ATOM      2  CA  LYS A   2      13.000  13.000  13.000  1.00  0.60           C\n"
        "TER\n"
    )
    assert _mean_plddt_from_pdb(fractional_pdb) == 70.0


def test_esmfold_fold_persists_artifact(monkeypatch):
    """A valid sequence with no accession folds via ESMFold and is persisted."""
    monkeypatch.setattr(structure_module, "_esmfold_predict_pdb", lambda seq: _FAKE_PDB)

    saved = {}
    monkeypatch.setattr(
        structure_module,
        "_save_structure_artifact",
        lambda structure_id, pdb_text, session_state=None: saved.update(
            {"id": structure_id, "pdb": pdb_text}
        )
        or {
            "artifact_path": f"s3://bucket/{structure_id}.pdb",
            "artifact_rel_path": f"workflows/w/04_structure_prediction/structures/{structure_id}.pdb",
            "artifact_format": "pdb",
        },
    )

    toolkit = StructurePredictionToolkit()
    result = toolkit.predict_structures("MKTAYIAKQR", return_format="list")

    assert len(result) == 1
    record = result[0]
    assert record["valid"] is True
    assert record["source"] == "esmfold"
    assert record["length"] == 10
    assert record["mean_plddt"] == 70.0
    assert record["artifact_path"].endswith("struct_001.pdb")
    assert saved["pdb"] == _FAKE_PDB


def test_alphafold_db_preferred_when_accession_present(monkeypatch):
    """When an accession is provided, AlphaFold DB retrieval is attempted first."""
    monkeypatch.setattr(
        structure_module,
        "_alphafold_db_fetch",
        lambda accession: (_FAKE_PDB, {"uniprot_accession": accession}),
    )

    def _fold_should_not_run(seq):  # pragma: no cover - guard
        raise AssertionError("ESMFold should not be called when DB hit occurs")

    monkeypatch.setattr(structure_module, "_esmfold_predict_pdb", _fold_should_not_run)
    monkeypatch.setattr(
        structure_module,
        "_save_structure_artifact",
        lambda structure_id, pdb_text, session_state=None: {
            "artifact_path": f"s3://bucket/{structure_id}.pdb",
            "artifact_rel_path": f"r/{structure_id}.pdb",
            "artifact_format": "pdb",
        },
    )

    toolkit = StructurePredictionToolkit()
    result = toolkit.predict_structures(
        "MKTAYIAKQR", uniprot_accessions="P12345", return_format="list"
    )

    assert result[0]["source"] == "alphafold_db"
    assert result[0]["uniprot_accession"] == "P12345"


def test_db_miss_falls_back_to_folding(monkeypatch):
    monkeypatch.setattr(structure_module, "_alphafold_db_fetch", lambda accession: None)
    monkeypatch.setattr(structure_module, "_esmfold_predict_pdb", lambda seq: _FAKE_PDB)
    monkeypatch.setattr(
        structure_module,
        "_save_structure_artifact",
        lambda structure_id, pdb_text, session_state=None: {
            "artifact_path": f"s3://bucket/{structure_id}.pdb",
            "artifact_rel_path": f"r/{structure_id}.pdb",
            "artifact_format": "pdb",
        },
    )

    toolkit = StructurePredictionToolkit()
    result = toolkit.predict_structures(
        "MKTAYIAKQR", uniprot_accessions="P12345", return_format="list"
    )

    assert result[0]["source"] == "esmfold"


def test_invalid_and_overlength_sequences_flagged_without_aborting(monkeypatch):
    """A bad batch member is flagged; the good one still folds."""
    monkeypatch.setattr(structure_module, "_esmfold_predict_pdb", lambda seq: _FAKE_PDB)
    monkeypatch.setattr(
        structure_module,
        "_save_structure_artifact",
        lambda structure_id, pdb_text, session_state=None: {
            "artifact_path": f"s3://bucket/{structure_id}.pdb",
            "artifact_rel_path": f"r/{structure_id}.pdb",
            "artifact_format": "pdb",
        },
    )

    toolkit = StructurePredictionToolkit()
    result = toolkit.predict_structures(
        ["MKTAYIAKQR", "123!!!", "A" * 5000],
        max_sequence_length=400,
        return_format="list",
    )

    assert len(result) == 3
    assert result[0]["valid"] is True
    assert result[1]["valid"] is False and "Unsupported" in result[1]["error"]
    assert result[2]["valid"] is False and "exceeds ESMFold max" in result[2]["error"]


def test_summary_return_reports_counts(monkeypatch):
    monkeypatch.setattr(structure_module, "_esmfold_predict_pdb", lambda seq: _FAKE_PDB)
    monkeypatch.setattr(
        structure_module,
        "_save_structure_artifact",
        lambda structure_id, pdb_text, session_state=None: {
            "artifact_path": f"s3://bucket/{structure_id}.pdb",
            "artifact_rel_path": f"r/{structure_id}.pdb",
            "artifact_format": "pdb",
        },
    )

    toolkit = StructurePredictionToolkit()
    summary = toolkit.predict_structures(["MKTAYIAKQR", "bad!"], return_format="summary")

    assert summary["count_total"] == 2
    assert summary["count_valid"] == 1
    assert summary["count_failed"] == 1
    assert summary["by_source"] == {"esmfold": 1}
    assert "preview" in summary
