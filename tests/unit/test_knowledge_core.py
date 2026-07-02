#!/usr/bin/env python
# coding: utf-8
"""
Unit tests for the shared RAG / knowledge core (cs_copilot/knowledge) and the
generalized research_agent wiring.

These cover the foundation slice: namespace→table mapping, that build_hic_knowledge
still targets the existing hic table via the shared store, that the research_agent
auto-registers, and that the retrieval toolkit degrades gracefully when the corpus
DB is not configured. No live Postgres or embedding-model download is required.
"""

import pytest

from cs_copilot.knowledge import KnowledgeRetrievalToolkit, KnowledgeStore
from cs_copilot.knowledge.store import _table_for


class TestNamespaceMapping:
    def test_hic_namespace_is_backward_compatible(self):
        # The mined corpus must keep resolving to the existing table.
        assert _table_for("hic") == "hic_document_chunks"

    def test_namespaces_are_sanitized(self):
        assert _table_for("session:abc123") == "session_abc123_document_chunks"
        assert _table_for("Web/Thread 7") == "web_thread_7_document_chunks"

    def test_empty_namespace_falls_back(self):
        assert _table_for("") == "default_document_chunks"
        assert _table_for("   ") == "default_document_chunks"

    def test_store_records_namespace_and_table_without_connecting(self):
        # Construction must not touch Postgres or load the embedder.
        store = KnowledgeStore(namespace="hic", db_url="postgresql+psycopg://x/y")
        assert store.namespace == "hic"
        assert store.table_name == "hic_document_chunks"
        assert store._knowledge is None  # lazy


class TestHicDelegation:
    def test_build_hic_knowledge_targets_hic_table(self, monkeypatch):
        # build_hic_knowledge should delegate to the shared store and still point
        # at ai.hic_document_chunks (no behavior change for the mining pipeline).
        # Fake the agno vector classes so this asserts the mapping without a live
        # Postgres connection or an embedding-model download.
        import pathlib

        import agno.knowledge.embedder.fastembed as fe
        import agno.knowledge.knowledge as kn
        import agno.vectordb.pgvector as pgv

        class FakePgVector:
            def __init__(self, **kwargs):
                self.table_name = kwargs.get("table_name")
                self.schema = kwargs.get("schema")

        class FakeKnowledge:
            def __init__(self, vector_db=None, max_results=None):
                self.vector_db = vector_db
                self.max_results = max_results

        class FakeEmbedder:
            def __init__(self, *a, **k):
                pass

        monkeypatch.setattr(pgv, "PgVector", FakePgVector)
        monkeypatch.setattr(kn, "Knowledge", FakeKnowledge)
        monkeypatch.setattr(fe, "FastEmbedEmbedder", FakeEmbedder)

        from cs_copilot.pipelines.hic_mining.agents.knowledge import build_hic_knowledge
        from cs_copilot.pipelines.hic_mining.config import HicConfig

        config = HicConfig(
            pg_host="localhost",
            pg_port="5432",
            pg_user="u",
            pg_password="p",
            pg_database="d",
            contact_email=None,
            cache_dir=pathlib.Path("/tmp"),
        )
        knowledge = build_hic_knowledge(config)
        assert knowledge.vector_db.table_name == "hic_document_chunks"
        assert knowledge.vector_db.schema == "ai"


class TestResearchAgentRegistration:
    def test_research_agent_is_registered(self):
        from cs_copilot.agents.registry import list_available_agent_types

        assert "research_agent" in list_available_agent_types()

    def test_research_agent_factory_config_has_retrieval_tool(self, monkeypatch):
        # Force the "pgvector not configured" path so no DB/model is needed.
        monkeypatch.delenv("HIC_PG_USER", raising=False)
        monkeypatch.delenv("HIC_PG_PASSWORD", raising=False)
        monkeypatch.delenv("HIC_PG_DATABASE", raising=False)

        from cs_copilot.agents.factories import ResearchAgentFactory

        config = ResearchAgentFactory().get_agent_config()
        assert config.name == "research_agent"
        assert config.knowledge is None  # graceful tool-only mode
        assert any(isinstance(t, KnowledgeRetrievalToolkit) for t in config.tools)


class TestRetrievalToolkitDegradesGracefully:
    def test_search_corpus_returns_error_when_unconfigured(self, monkeypatch):
        monkeypatch.delenv("HIC_PG_USER", raising=False)
        monkeypatch.delenv("HIC_PG_PASSWORD", raising=False)
        monkeypatch.delenv("HIC_PG_DATABASE", raising=False)

        toolkit = KnowledgeRetrievalToolkit(namespace="hic")
        result = toolkit.search_corpus("hydrophobic interaction chromatography")
        assert "error" in result
        assert result["namespace"] == "hic"


class TestQsariaReportRagWiring:
    def test_qsar_report_agent_has_retrieval_tool(self):
        # QSARIA's report agent gains search_corpus so it can ground publication
        # introductions/citations in the user's uploaded corpus.
        from cs_copilot.agents.factories import QSARReportFactory

        config = QSARReportFactory().get_agent_config()
        assert config.name == "qsar_report_agent"
        assert any(isinstance(t, KnowledgeRetrievalToolkit) for t in config.tools)

    def test_qsar_report_still_registered(self):
        from cs_copilot.agents.registry import list_available_agent_types

        assert "qsar_report" in list_available_agent_types()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
