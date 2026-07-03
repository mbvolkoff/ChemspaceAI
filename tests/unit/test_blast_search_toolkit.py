#!/usr/bin/env python
# coding: utf-8
"""Tests for the online BLAST search toolkit (sequences -> NCBI qblast hits)."""

from __future__ import annotations

import pandas as pd
import pytest

import cs_copilot.tools as tools
import cs_copilot.tools.structure.blast_search_toolkit as blast_module
from cs_copilot.mcp.tools_registry import all_specs
from cs_copilot.tools.structure.blast_search_toolkit import (
    BlastSearchError,
    BlastSearchToolkit,
    _as_local_workdir,
    _make_batches,
    _parse_results,
    _submit_batches,
)

_SEQ_DF = pd.DataFrame(
    {
        "ID": [1, 2, 3],
        "VHH sequence": ["EVQLVESGGG", "AAVDEFGHIK", "MKTAYIAKQR"],
    }
)

# Minimal BLAST XML for one query with one alignment, matching NCBIXML's schema.
_HIT_XML = """<?xml version="1.0"?>
<!DOCTYPE BlastOutput PUBLIC "-//NCBI//NCBI BlastOutput/EN" "http://www.ncbi.nlm.nih.gov/dtd/NCBI_BlastOutput.dtd">
<BlastOutput>
<BlastOutput_program>blastp</BlastOutput_program>
<BlastOutput_version>BLASTP 2.13.0+</BlastOutput_version>
<BlastOutput_reference>x</BlastOutput_reference>
<BlastOutput_db>nr</BlastOutput_db>
<BlastOutput_query-ID>Query_1</BlastOutput_query-ID>
<BlastOutput_query-def>query_1</BlastOutput_query-def>
<BlastOutput_query-len>10</BlastOutput_query-len>
<BlastOutput_param><Parameters><Parameters_expect>0.001</Parameters_expect></Parameters></BlastOutput_param>
<BlastOutput_iterations>
<Iteration>
<Iteration_iter-num>1</Iteration_iter-num>
<Iteration_query-ID>Query_1</Iteration_query-ID>
<Iteration_query-def>query_1</Iteration_query-def>
<Iteration_query-len>10</Iteration_query-len>
<Iteration_hits>
<Hit>
<Hit_num>1</Hit_num>
<Hit_id>gi|123|ref|XP_001.1|</Hit_id>
<Hit_def>hypothetical protein [Homo sapiens]</Hit_def>
<Hit_accession>XP_001</Hit_accession>
<Hit_len>10</Hit_len>
<Hit_hsps>
<Hsp>
<Hsp_num>1</Hsp_num>
<Hsp_bit-score>20.0</Hsp_bit-score>
<Hsp_score>40</Hsp_score>
<Hsp_evalue>1e-05</Hsp_evalue>
<Hsp_query-from>1</Hsp_query-from>
<Hsp_query-to>10</Hsp_query-to>
<Hsp_hit-from>1</Hsp_hit-from>
<Hsp_hit-to>10</Hsp_hit-to>
<Hsp_query-frame>0</Hsp_query-frame>
<Hsp_hit-frame>0</Hsp_hit-frame>
<Hsp_identity>9</Hsp_identity>
<Hsp_positive>9</Hsp_positive>
<Hsp_gaps>0</Hsp_gaps>
<Hsp_align-len>10</Hsp_align-len>
<Hsp_qseq>EVQLVESGGG</Hsp_qseq>
<Hsp_hseq>EVQLVESGGA</Hsp_hseq>
<Hsp_midline>EVQLVESGG </Hsp_midline>
</Hsp>
</Hit_hsps>
</Hit>
</Iteration_hits>
</Iteration>
</BlastOutput_iterations>
</BlastOutput>
"""

_NO_HIT_XML = """<?xml version="1.0"?>
<!DOCTYPE BlastOutput PUBLIC "-//NCBI//NCBI BlastOutput/EN" "http://www.ncbi.nlm.nih.gov/dtd/NCBI_BlastOutput.dtd">
<BlastOutput>
<BlastOutput_program>blastp</BlastOutput_program>
<BlastOutput_version>BLASTP 2.13.0+</BlastOutput_version>
<BlastOutput_reference>x</BlastOutput_reference>
<BlastOutput_db>nr</BlastOutput_db>
<BlastOutput_query-ID>Query_1</BlastOutput_query-ID>
<BlastOutput_query-def>query_2</BlastOutput_query-def>
<BlastOutput_query-len>10</BlastOutput_query-len>
<BlastOutput_param><Parameters><Parameters_expect>0.001</Parameters_expect></Parameters></BlastOutput_param>
<BlastOutput_iterations>
<Iteration>
<Iteration_iter-num>1</Iteration_iter-num>
<Iteration_query-ID>Query_1</Iteration_query-ID>
<Iteration_query-def>query_2</Iteration_query-def>
<Iteration_query-len>10</Iteration_query-len>
<Iteration_hits>
</Iteration_hits>
</Iteration>
</BlastOutput_iterations>
</BlastOutput>
"""


def test_public_export_and_toolkit_registration():
    assert tools.BlastSearchToolkit is BlastSearchToolkit
    assert issubclass(BlastSearchError, Exception)
    toolkit = BlastSearchToolkit()
    assert toolkit.name == "blast_search"
    assert "blast_search_sequences" in toolkit.functions


def test_mcp_spec_registered():
    names = [spec.mcp_name for spec in all_specs()]
    assert "blast_search_sequences" in names


def test_make_batches_splits_by_batch_size():
    batches = _make_batches(_SEQ_DF, 2)
    assert [len(b) for b in batches] == [2, 1]


def test_make_batches_rejects_non_positive_batch_size():
    with pytest.raises(BlastSearchError):
        _make_batches(_SEQ_DF, 0)


def test_as_local_workdir_rejects_s3_path():
    with pytest.raises(BlastSearchError):
        _as_local_workdir("s3://bucket/blast/cache")


def test_as_local_workdir_creates_directory(tmp_path):
    target = tmp_path / "cache" / "blast"
    resolved = _as_local_workdir(str(target))
    assert resolved == target.resolve()
    assert resolved.is_dir()


def test_submit_batches_skips_cached_and_calls_qblast_for_pending(tmp_path, monkeypatch):
    workdir = tmp_path
    # Batch 1 already cached.
    (workdir / "batch_01.xml").write_text(_HIT_XML)

    calls = []

    class _FakeHandle:
        def __init__(self, text):
            self._text = text

        def read(self):
            return self._text

        def close(self):
            pass

    def fake_qblast(program, database, fasta, expect, hitlist_size, format_type):
        calls.append((program, database, expect, hitlist_size, format_type))
        return _FakeHandle(_NO_HIT_XML)

    monkeypatch.setattr(blast_module, "_run_batch", blast_module._run_batch)
    import Bio.Blast.NCBIWWW as ncbiwww  # noqa: N813

    monkeypatch.setattr(ncbiwww, "qblast", fake_qblast)

    batches = _make_batches(_SEQ_DF, 2)  # 2 batches: rows [0,1] and [2]
    stats = _submit_batches(
        batches,
        "ID",
        "VHH sequence",
        workdir,
        program="blastp",
        database="nr",
        expect=0.001,
        hitlist_size=5,
        max_workers=2,
    )

    assert stats == {"cached": 1, "submitted": 1}
    assert len(calls) == 1
    assert (workdir / "batch_02.xml").exists()


def test_parse_results_flattens_hits_and_no_hit_rows(tmp_path):
    (tmp_path / "batch_01.xml").write_text(_HIT_XML)
    (tmp_path / "batch_02.xml").write_text(_NO_HIT_XML)

    df = _parse_results(tmp_path, num_batches=2)

    assert len(df) == 2
    hit_row = df[df["hit_id"].notna()].iloc[0]
    assert hit_row["hit_id"] == "gi|123|ref|XP_001.1|"
    assert hit_row["identity_%"] == 90.0
    assert hit_row["gaps"] == 0

    no_hit_row = df[df["hit_id"].isna()].iloc[0]
    assert pd.isna(no_hit_row["evalue"])


def test_blast_search_sequences_end_to_end(tmp_path, monkeypatch):
    input_csv = tmp_path / "sequences.csv"
    _SEQ_DF.to_csv(input_csv, index=False)
    output_csv = tmp_path / "results.csv"
    workdir = tmp_path / "cache"

    class _FakeHandle:
        def __init__(self, text):
            self._text = text

        def read(self):
            return self._text

        def close(self):
            pass

    def fake_qblast(program, database, fasta, expect, hitlist_size, format_type):
        # First submitted batch gets a hit, subsequent ones don't.
        xml = _HIT_XML if "1" in fasta.splitlines()[0] else _NO_HIT_XML
        return _FakeHandle(xml)

    import Bio.Blast.NCBIWWW as ncbiwww  # noqa: N813

    monkeypatch.setattr(ncbiwww, "qblast", fake_qblast)

    toolkit = BlastSearchToolkit()
    result = toolkit.blast_search_sequences(
        input_csv=str(input_csv),
        output_csv=str(output_csv),
        batch_size=1,
        max_workers=2,
        workdir=str(workdir),
    )

    assert result["output_csv"] == str(output_csv)
    assert result["rows_in"] == 3
    assert result["num_batches"] == 3
    assert result["batches_submitted"] == 3
    assert result["batches_cached"] == 0
    assert result["total_hits"] == 1
    assert result["queries_with_no_hit"] == 2
    assert output_csv.exists()
    # Interop: the hit table is exposed for the UI download convention and
    # published into shared session state for downstream agents.
    assert result["file"] == str(output_csv)


def test_blast_search_publishes_results_to_session_state(tmp_path, monkeypatch):
    input_csv = tmp_path / "sequences.csv"
    _SEQ_DF.to_csv(input_csv, index=False)

    class _FakeHandle:
        def __init__(self, text):
            self._text = text

        def read(self):
            return self._text

        def close(self):
            pass

    import Bio.Blast.NCBIWWW as ncbiwww  # noqa: N813

    monkeypatch.setattr(
        ncbiwww, "qblast", lambda *a, **k: _FakeHandle(_NO_HIT_XML)
    )

    session_state: dict = {}
    toolkit = BlastSearchToolkit()
    result = toolkit.blast_search_sequences(
        input_csv=str(input_csv),
        output_csv=str(tmp_path / "results.csv"),
        batch_size=1,
        max_workers=1,
        workdir=str(tmp_path / "cache"),
        session_state=session_state,
    )

    assert session_state["data_file_paths"]["blast_results_path"] == result["output_csv"]
    datasets = session_state["session_objects"]["datasets"]
    assert any(rec.get("kind") == "blast_hits" for rec in datasets.values())


def test_blast_search_falls_back_to_session_state_input(tmp_path, monkeypatch):
    seq_csv = tmp_path / "upstream_sequences.csv"
    _SEQ_DF.to_csv(seq_csv, index=False)

    class _FakeHandle:
        def __init__(self, text):
            self._text = text

        def read(self):
            return self._text

        def close(self):
            pass

    import Bio.Blast.NCBIWWW as ncbiwww  # noqa: N813

    monkeypatch.setattr(
        ncbiwww, "qblast", lambda *a, **k: _FakeHandle(_NO_HIT_XML)
    )

    session_state = {"data_file_paths": {"dataset_path": str(seq_csv)}}
    toolkit = BlastSearchToolkit()
    # No input_csv passed: it must resolve from the upstream session-state table.
    result = toolkit.blast_search_sequences(
        output_csv=str(tmp_path / "results.csv"),
        batch_size=1,
        max_workers=1,
        workdir=str(tmp_path / "cache"),
        session_state=session_state,
    )
    assert result["rows_in"] == 3


def test_blast_search_no_input_and_no_session_state_raises(tmp_path):
    toolkit = BlastSearchToolkit()
    with pytest.raises(BlastSearchError):
        toolkit.blast_search_sequences(workdir=str(tmp_path / "cache"))


def test_blast_search_sequences_missing_column_raises(tmp_path):
    input_csv = tmp_path / "sequences.csv"
    _SEQ_DF.to_csv(input_csv, index=False)

    toolkit = BlastSearchToolkit()
    with pytest.raises(BlastSearchError):
        toolkit.blast_search_sequences(
            input_csv=str(input_csv),
            id_column="not_a_column",
            workdir=str(tmp_path / "cache"),
        )
