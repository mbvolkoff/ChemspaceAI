#!/usr/bin/env python
# coding: utf-8
"""
Unit tests for DOI ingestion (cs_copilot.knowledge.ingestion_toolkit).

The open-access fetch (fetch_fulltext), the corpus store, and PDF extraction are
all faked, so no network, Postgres, or embedding model is required.
"""

from types import SimpleNamespace

import pytest

from cs_copilot.knowledge import CorpusIngestionToolkit
from cs_copilot.knowledge.ingestion_toolkit import _normalize_doi


class FakeStore:
    def __init__(self):
        self.calls = []

    def ingest(self, text, *, name=None, metadata=None):
        self.calls.append({"text": text, "name": name, "metadata": metadata})


def _set_hic_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HIC_PG_USER", "u")
    monkeypatch.setenv("HIC_PG_PASSWORD", "p")
    monkeypatch.setenv("HIC_PG_DATABASE", "d")
    monkeypatch.setenv("CONTACT_EMAIL", "me@example.com")
    monkeypatch.setenv("HIC_CACHE_DIR", str(tmp_path / "cache"))


def _fake_fetch(monkeypatch, *, fetched_path):
    import cs_copilot.pipelines.hic_mining.sources.fulltext_fetch as ft

    def fake_fetch_fulltext(source, *, cache_dir, contact_email, timeout_seconds=30.0):
        return SimpleNamespace(fetched_path=fetched_path, content_type="pdf", oa_status="gold")

    monkeypatch.setattr(ft, "fetch_fulltext", fake_fetch_fulltext)


def _fake_extraction(monkeypatch, chunks):
    import cs_copilot.pipelines.hic_mining.extraction.chunking as ch
    import cs_copilot.pipelines.hic_mining.extraction.pdf_extract as pe

    class FakeDoc:
        def combined_text(self):
            return "body"

    monkeypatch.setattr(pe, "extract", lambda p: FakeDoc())
    monkeypatch.setattr(ch, "chunk_text", lambda t, **kw: list(chunks))


class TestNormalizeDoi:
    def test_strips_url_and_scheme_prefixes(self):
        assert _normalize_doi("10.1/abc") == "10.1/abc"
        assert _normalize_doi("https://doi.org/10.1/abc") == "10.1/abc"
        assert _normalize_doi("http://dx.doi.org/10.1/abc") == "10.1/abc"
        assert _normalize_doi("doi:10.1/abc") == "10.1/abc"
        assert _normalize_doi("  10.1/abc/ ") == "10.1/abc"


class TestIngestDoi:
    def test_ingests_open_access_paper_into_target_namespace(self, monkeypatch, tmp_path):
        _set_hic_env(monkeypatch, tmp_path)
        pdf = tmp_path / "paper.pdf"
        pdf.write_text("x")
        _fake_fetch(monkeypatch, fetched_path=pdf)
        _fake_extraction(monkeypatch, chunks=["a", "b"])

        store = FakeStore()
        import cs_copilot.knowledge.ingestion_toolkit as itk

        monkeypatch.setattr(itk, "default_knowledge_store", lambda ns: store)

        state = {}
        result = CorpusIngestionToolkit().ingest_doi(
            "https://doi.org/10.1/abc",
            session_state=state.setdefault("s", {"research": {"active_namespace": "session:t1"}}),
        )

        assert result["doi"] == "10.1/abc"
        assert result["chunks"] == 2
        assert result["namespace"] == "session:t1"
        assert len(store.calls) == 2
        # provenance metadata tags the DOI + source
        assert store.calls[0]["metadata"]["source"] == "doi"
        assert store.calls[0]["metadata"]["doi"] == "10.1/abc"

    def test_closed_access_doi_returns_error(self, monkeypatch, tmp_path):
        _set_hic_env(monkeypatch, tmp_path)
        _fake_fetch(monkeypatch, fetched_path=None)  # no OA route

        result = CorpusIngestionToolkit().ingest_doi(
            "10.1/closed", session_state={"research": {"active_namespace": "session:t1"}}
        )
        assert "error" in result
        assert result["doi"] == "10.1/closed"

    def test_no_active_corpus_returns_error_without_fetching(self, monkeypatch):
        # No namespace anywhere -> must error before touching config/network.
        result = CorpusIngestionToolkit().ingest_doi("10.1/abc", session_state=None)
        assert "error" in result
        assert "corpus" in result["error"].lower()

    def test_empty_doi_returns_error(self):
        assert "error" in CorpusIngestionToolkit().ingest_doi("   ")


class TestAgentWiring:
    def test_research_agent_has_ingestion_tool(self, monkeypatch):
        monkeypatch.delenv("HIC_PG_USER", raising=False)
        monkeypatch.delenv("HIC_PG_PASSWORD", raising=False)
        monkeypatch.delenv("HIC_PG_DATABASE", raising=False)
        from cs_copilot.agents.factories import ResearchAgentFactory

        config = ResearchAgentFactory().get_agent_config()
        assert any(isinstance(t, CorpusIngestionToolkit) for t in config.tools)

    def test_qsar_report_has_ingestion_tool(self):
        from cs_copilot.agents.factories import QSARReportFactory

        config = QSARReportFactory().get_agent_config()
        assert any(isinstance(t, CorpusIngestionToolkit) for t in config.tools)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
