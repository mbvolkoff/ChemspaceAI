#!/usr/bin/env python
# coding: utf-8
"""Tests for the PubMed literature search toolkit (Bio.Entrez wrapper)."""

from __future__ import annotations

import pandas as pd
import pytest

import cs_copilot.tools as tools
from cs_copilot.mcp.tools_registry import all_specs
from cs_copilot.tools.databases.pubmed import (
    DEFAULT_QUERY,
    PubmedSearchError,
    PubmedSearchToolkit,
    _extract_doi,
    _records_to_dataframe,
)

_MEDLINE_RECORD_WITH_DOI = {
    "PMID": "12345678",
    "TI": "HIC profiling of VHH nanobodies",
    "JT": "mAbs",
    "DP": "2024 Jan",
    "AU": ["Doe J", "Smith A"],
    "AID": ["10.1080/example [doi]", "mabs-2024-0001 [pii]"],
    "AB": "An abstract about hydrophobic interaction chromatography.",
}

_MEDLINE_RECORD_NO_DOI = {
    "PMID": "87654321",
    "TI": "Nanobody developability review",
    "JT": "Antibodies",
    "DP": "2023 Dec",
    "AU": ["Lee K"],
    "AB": "A review abstract.",
}


def test_public_export_and_toolkit_registration():
    assert tools.PubmedSearchToolkit is PubmedSearchToolkit
    assert issubclass(PubmedSearchError, Exception)
    toolkit = PubmedSearchToolkit()
    assert toolkit.name == "pubmed_search"
    assert "search_pubmed_papers" in toolkit.functions


def test_mcp_spec_registered():
    names = [spec.mcp_name for spec in all_specs()]
    assert "search_pubmed_papers" in names


def test_extract_doi_finds_doi_suffixed_aid():
    assert _extract_doi(_MEDLINE_RECORD_WITH_DOI) == "10.1080/example"


def test_extract_doi_returns_none_when_absent():
    assert _extract_doi(_MEDLINE_RECORD_NO_DOI) is None


def test_records_to_dataframe_shapes_expected_columns():
    df = _records_to_dataframe([_MEDLINE_RECORD_WITH_DOI, _MEDLINE_RECORD_NO_DOI])

    assert list(df.columns) == [
        "pmid",
        "title",
        "journal",
        "pub_date",
        "authors",
        "doi",
        "url",
        "abstract",
    ]
    assert len(df) == 2
    first = df.iloc[0]
    assert first["pmid"] == "12345678"
    assert first["authors"] == "Doe J; Smith A"
    assert first["doi"] == "10.1080/example"
    assert first["url"] == "https://pubmed.ncbi.nlm.nih.gov/12345678/"

    second = df.iloc[1]
    assert second["doi"] is None


def test_search_pubmed_papers_rejects_non_positive_max_results():
    toolkit = PubmedSearchToolkit()
    with pytest.raises(PubmedSearchError):
        toolkit.search_pubmed_papers(max_results=0)


def test_search_pubmed_papers_end_to_end(tmp_path, monkeypatch):
    import Bio.Entrez as entrez  # noqa: N813
    import Bio.Medline as medline  # noqa: N813

    class _FakeHandle:
        def __init__(self, value):
            self.value = value

        def close(self):
            pass

    def fake_esearch(db, term, retmax, sort):
        assert db == "pubmed"
        assert term == DEFAULT_QUERY
        return _FakeHandle(None)

    def fake_read(handle):
        return {"IdList": ["12345678", "87654321"], "Count": "2"}

    def fake_efetch(db, id, rettype, retmode):
        assert db == "pubmed"
        assert rettype == "medline"
        return _FakeHandle(id)  # carry the batch of ids through as a stand-in "handle"

    def fake_parse(handle):
        assert handle.value == ["12345678", "87654321"]
        return iter([_MEDLINE_RECORD_WITH_DOI, _MEDLINE_RECORD_NO_DOI])

    monkeypatch.setattr(entrez, "esearch", fake_esearch)
    monkeypatch.setattr(entrez, "read", fake_read)
    monkeypatch.setattr(entrez, "efetch", fake_efetch)
    monkeypatch.setattr(medline, "parse", fake_parse)
    monkeypatch.setattr("time.sleep", lambda *_: None)

    output_csv = tmp_path / "results.csv"
    urls_output = tmp_path / "results_urls.txt"

    session_state: dict = {}
    toolkit = PubmedSearchToolkit()
    result = toolkit.search_pubmed_papers(
        output_csv=str(output_csv),
        save_urls_txt=True,
        urls_output=str(urls_output),
        contact_email="test@example.com",
        session_state=session_state,
    )

    assert result["output_csv"] == str(output_csv)
    assert result["urls_output"] == str(urls_output)
    assert result["query"] == DEFAULT_QUERY
    assert result["total_count"] == 2
    assert result["fetched_count"] == 2
    assert output_csv.exists()
    assert urls_output.exists()

    # Interop: results exposed for the UI download convention and published
    # into shared session state for downstream agents.
    assert result["file"] == str(output_csv)
    assert session_state["data_file_paths"]["pubmed_results_path"] == str(output_csv)
    assert session_state["data_file_paths"]["pubmed_urls_path"] == str(urls_output)
    datasets = session_state["session_objects"]["datasets"]
    assert any(rec.get("kind") == "pubmed_literature" for rec in datasets.values())

    saved = pd.read_csv(output_csv)
    assert len(saved) == 2
    urls_text = urls_output.read_text().strip().splitlines()
    assert "https://pubmed.ncbi.nlm.nih.gov/12345678/" in urls_text
