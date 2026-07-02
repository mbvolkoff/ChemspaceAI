#!/usr/bin/env python
# coding: utf-8
"""
Unit tests for the document-ingestion slice of the RAG knowledge core:
DocumentIngestor / ingest_documents, session-scoped namespace resolution in
search_corpus, and best-effort corpus teardown. No live Postgres or embedding
model is required — extraction, the store, and the corpus factory are faked.
"""

import pytest

from cs_copilot.knowledge import KnowledgeRetrievalToolkit, KnowledgeStore
from cs_copilot.knowledge.ingestion import DocumentIngestor
from cs_copilot.knowledge.store import _table_for


class FakeStore:
    """Records ingest() calls instead of touching pgvector."""

    def __init__(self):
        self.calls = []

    def ingest(self, text, *, name=None, metadata=None):
        self.calls.append({"text": text, "name": name, "metadata": metadata})


def _fake_extraction(monkeypatch, *, chunks, raise_for_suffix=None):
    """Patch the HIC extract()/chunk_text() the ingestor imports at call time."""
    import cs_copilot.pipelines.hic_mining.extraction.chunking as ch
    import cs_copilot.pipelines.hic_mining.extraction.pdf_extract as pe

    class FakeDoc:
        def combined_text(self):
            return "body text"

    def fake_extract(path):
        from pathlib import Path

        if raise_for_suffix and Path(path).suffix == raise_for_suffix:
            raise ValueError(f"Unsupported document type for extraction: {path}")
        return FakeDoc()

    monkeypatch.setattr(pe, "extract", fake_extract)
    monkeypatch.setattr(ch, "chunk_text", lambda text, **kw: list(chunks))


class TestDocumentIngestor:
    def test_ingest_path_embeds_one_chunk_per_chunk_with_metadata(self, monkeypatch, tmp_path):
        _fake_extraction(monkeypatch, chunks=["a", "b", "c"])
        store = FakeStore()
        f = tmp_path / "paper.pdf"
        f.write_text("x")

        result = DocumentIngestor(store).ingest_path(f)

        assert result.document == "paper.pdf"
        assert result.chunks == 3
        assert len(store.calls) == 3
        first = store.calls[0]
        assert first["name"] == "paper.pdf"
        assert first["metadata"] == {
            "document": "paper.pdf",
            "chunk_index": "0",
            "source": "upload",
        }
        assert store.calls[2]["metadata"]["chunk_index"] == "2"

    def test_empty_document_ingests_nothing(self, monkeypatch, tmp_path):
        _fake_extraction(monkeypatch, chunks=[])
        store = FakeStore()
        f = tmp_path / "empty.pdf"
        f.write_text("x")

        result = DocumentIngestor(store).ingest_path(f)

        assert result.chunks == 0
        assert store.calls == []


class TestIngestDocuments:
    def test_per_file_error_does_not_abort_batch(self, monkeypatch, tmp_path):
        import cs_copilot.knowledge.ingestion as ing_mod

        store = FakeStore()
        monkeypatch.setattr(ing_mod, "default_knowledge_store", lambda ns: store)
        _fake_extraction(monkeypatch, chunks=["c0"], raise_for_suffix=".txt")

        good = tmp_path / "a.pdf"
        good.write_text("x")
        bad = tmp_path / "b.txt"
        bad.write_text("x")

        results = ing_mod.ingest_documents([good, bad], "session:t1")

        assert len(results) == 2
        ok = [r for r in results if not r.error]
        err = [r for r in results if r.error]
        assert len(ok) == 1 and ok[0].chunks == 1
        assert len(err) == 1 and "Unsupported" in err[0].error


class TestSearchCorpusNamespaceResolution:
    def test_resolution_order_explicit_then_state_then_default(self, monkeypatch):
        import cs_copilot.knowledge.toolkit as tk

        seen = {}

        class NS_Store:
            def __init__(self, ns):
                seen["ns"] = ns

            def search(self, query, max_results=10):
                return []

        monkeypatch.setattr(tk, "default_knowledge_store", lambda ns: NS_Store(ns))
        toolkit = KnowledgeRetrievalToolkit(namespace="hic")

        toolkit.search_corpus("q", namespace="explicit")
        assert seen["ns"] == "explicit"

        toolkit.search_corpus("q", session_state={"research": {"active_namespace": "session:t1"}})
        assert seen["ns"] == "session:t1"

        toolkit.search_corpus("q")
        assert seen["ns"] == "hic"


class TestLifecycle:
    def test_session_namespace_isolated_from_hic(self):
        assert _table_for("session:t1") == "session_t1_document_chunks"
        assert _table_for("session:t1") != _table_for("hic")

    def test_hic_namespace_is_backward_compatible(self):
        assert _table_for("hic") == "hic_document_chunks"

    def test_long_session_namespace_stays_within_postgres_identifier_limit(self):
        # A real Chainlit thread id is a 36-char UUID; the naive table name would
        # overflow once PgVector derives idx_{table}_content_hash (63-char cap).
        ns = "session:4a1bbba0-69a4-4a91-85f0-0cb59d636f32"
        table = _table_for(ns)
        assert len(table) <= 46
        # The longest derived index name must fit Postgres's 63-char limit.
        assert len(f"idx_{table}_content_hash") <= 63

    def test_long_namespace_is_deterministic_and_isolated(self):
        a = "session:4a1bbba0-69a4-4a91-85f0-0cb59d636f32"
        b = "session:ffffffff-0000-1111-2222-333344445555"
        assert _table_for(a) == _table_for(a)  # deterministic
        assert _table_for(a) != _table_for(b)  # isolated per session

    def test_drop_is_best_effort_and_never_raises(self):
        # Unreachable DB: drop() must swallow the connection error, not raise.
        KnowledgeStore("session:t1", "postgresql+psycopg://u:p@127.0.0.1:1/none").drop()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
