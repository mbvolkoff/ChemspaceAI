#!/usr/bin/env python
# coding: utf-8
"""
Tests for the HIC mining Postgres repository (mocked SQLAlchemy engine,
no real database — matches
cs_copilot.tools.databases.chembl_fetcher tests' mocking style).
"""

import json
from unittest.mock import MagicMock

import pytest

from cs_copilot.pipelines.hic_mining.db.repository import HicRepository, canonical_source_url
from cs_copilot.pipelines.hic_mining.schemas import HICMeasurement, PlabdabEntry, SourceId


def _mock_engine_returning(fetchone_value=None, fetchall_value=None, rowcount=1):
    engine = MagicMock()
    conn = MagicMock()
    conn.execute.return_value.fetchone.return_value = fetchone_value
    conn.execute.return_value.fetchall.return_value = fetchall_value or []
    conn.execute.return_value.rowcount = rowcount
    engine.begin.return_value.__enter__.return_value = conn
    engine.connect.return_value.__enter__.return_value = conn
    return engine, conn


def _mock_engine_with_mappings(mapping_fetchone_value=None, mapping_fetchall_value=None):
    """For methods using conn.execute(...).mappings().fetchone()/fetchall()."""
    engine = MagicMock()
    conn = MagicMock()
    conn.execute.return_value.mappings.return_value.fetchone.return_value = mapping_fetchone_value
    conn.execute.return_value.mappings.return_value.fetchall.return_value = (
        mapping_fetchall_value or []
    )
    engine.begin.return_value.__enter__.return_value = conn
    engine.connect.return_value.__enter__.return_value = conn
    return engine, conn


class TestSetStatus:
    def test_rejects_invalid_status(self):
        engine, _ = _mock_engine_returning()
        repo = HicRepository(engine)
        with pytest.raises(ValueError):
            repo.set_status("X1", "not_a_real_status")

    def test_executes_upsert_for_valid_status(self):
        engine, conn = _mock_engine_returning()
        repo = HicRepository(engine)
        repo.set_status("X1", "resolved")
        conn.execute.assert_called_once()
        sql_text = str(conn.execute.call_args[0][0])
        assert "ON CONFLICT (plabdab_id)" in sql_text
        params = conn.execute.call_args[0][1]
        assert params["id"] == "X1"
        assert params["status"] == "resolved"


class TestGetPending:
    def test_returns_plabdab_ids(self):
        engine, conn = _mock_engine_returning(fetchall_value=[("A1",), ("A2",)])
        repo = HicRepository(engine)
        result = repo.get_pending(["pending"])
        assert result == ["A1", "A2"]

    def test_applies_limit_param(self):
        engine, conn = _mock_engine_returning(fetchall_value=[])
        repo = HicRepository(engine)
        repo.get_pending(["pending"], limit=5)
        params = conn.execute.call_args[0][1]
        assert params["limit"] == 5

    def test_source_type_filter_joins_documents(self):
        engine, conn = _mock_engine_returning(fetchall_value=[])
        repo = HicRepository(engine)
        repo.get_pending(["pending", "resolved"], source_type="doi")
        sql_text = str(conn.execute.call_args[0][0])
        assert "JOIN documents" in sql_text
        assert "d.source_type = :source_type" in sql_text


class TestUpsertDocument:
    def test_returns_document_id_and_normalizes_source_id(self):
        engine, conn = _mock_engine_returning(fetchone_value=(42,))
        repo = HicRepository(engine)
        source = SourceId(
            source_type="doi", value="10.1234/x", doi="10.1234/x", match_confidence=0.9
        )
        document_id = repo.upsert_document(source, oa_status="gold")
        assert document_id == 42
        params = conn.execute.call_args[0][1]
        assert params["source_id"] == "doi:10.1234/x"
        assert params["oa_status"] == "gold"

    def test_computes_and_stores_source_url(self):
        engine, conn = _mock_engine_returning(fetchone_value=(42,))
        repo = HicRepository(engine)
        source = SourceId(
            source_type="doi", value="10.1234/x", doi="10.1234/x", match_confidence=0.9
        )
        repo.upsert_document(source)
        params = conn.execute.call_args[0][1]
        assert params["source_url"] == "https://doi.org/10.1234/x"


class TestCanonicalSourceUrl:
    def test_prefers_doi(self):
        source = SourceId(
            source_type="doi",
            value="10.1/x",
            doi="10.1/x",
            pmid="123",
            pmcid="PMC1",
            pdf_url="https://example.com/x.pdf",
            match_confidence=0.9,
        )
        assert canonical_source_url(source) == "https://doi.org/10.1/x"

    def test_falls_back_to_pmid_when_no_doi(self):
        source = SourceId(source_type="pmid", value="123", pmid="123", match_confidence=0.9)
        assert canonical_source_url(source) == "https://pubmed.ncbi.nlm.nih.gov/123/"

    def test_falls_back_to_pmcid_when_no_doi_or_pmid(self):
        source = SourceId(source_type="pmcid", value="PMC1", pmcid="PMC1", match_confidence=0.9)
        assert canonical_source_url(source) == "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1/"

    def test_falls_back_to_pdf_url_when_no_identifiers(self):
        source = SourceId(
            source_type="unknown",
            value="x",
            pdf_url="https://example.com/x.pdf",
            match_confidence=0.5,
        )
        assert canonical_source_url(source) == "https://example.com/x.pdf"

    def test_none_when_nothing_available(self):
        source = SourceId(source_type="unknown", value="x", match_confidence=0.5)
        assert canonical_source_url(source) is None


class TestUpsertNanobody:
    def test_returns_nanobody_id(self):
        engine, conn = _mock_engine_returning(fetchone_value=(7,))
        repo = HicRepository(engine)
        entry = PlabdabEntry(plabdab_id="X1", origin_db="GenBank", chain_type="VHH", sequence="QVQ")
        nanobody_id = repo.upsert_nanobody(entry, document_id=42)
        assert nanobody_id == 7
        params = conn.execute.call_args[0][1]
        assert params["plabdab_id"] == "X1"
        assert params["document_id"] == 42


class TestUpsertMeasurements:
    def test_no_measurements_is_noop(self):
        engine, conn = _mock_engine_returning()
        repo = HicRepository(engine)
        inserted = repo.upsert_measurements(
            [], nanobody_id=1, document_id=1, model_id="m", prompt_version="v1"
        )
        assert inserted == 0
        conn.execute.assert_not_called()

    def test_inserts_each_measurement(self):
        engine, conn = _mock_engine_returning(rowcount=1)
        repo = HicRepository(engine)
        measurements = [
            HICMeasurement(source_snippet="a", confidence=0.9),
            HICMeasurement(source_snippet="b", confidence=0.5),
        ]
        inserted = repo.upsert_measurements(
            measurements,
            nanobody_id=1,
            document_id=1,
            model_id="deepseek-chat",
            prompt_version="hic-mining-v1",
        )
        assert inserted == 2
        assert conn.execute.call_count == 2


class TestFindMeasurements:
    def test_returns_mapped_rows(self):
        rows = [{"measurement_id": 1, "confidence": 0.9}, {"measurement_id": 2, "confidence": 0.8}]
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=rows)
        repo = HicRepository(engine)
        result = repo.find_measurements(plabdab_id="X1")
        assert result == rows

    def test_filters_by_nanobody_name(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=[])
        repo = HicRepository(engine)
        repo.find_measurements(nanobody_name="Nb123")
        sql_text = str(conn.execute.call_args[0][0])
        assert "ILIKE" in sql_text
        params = conn.execute.call_args[0][1]
        assert params["name"] == "%Nb123%"

    def test_applies_min_confidence(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=[])
        repo = HicRepository(engine)
        repo.find_measurements(min_confidence=0.7)
        params = conn.execute.call_args[0][1]
        assert params["min_confidence"] == 0.7

    def test_filters_by_chain_type(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=[])
        repo = HicRepository(engine)
        repo.find_measurements(chain_type="VNAR")
        sql_text = str(conn.execute.call_args[0][0])
        assert "n.chain_type = :chain_type" in sql_text
        params = conn.execute.call_args[0][1]
        assert params["chain_type"] == "VNAR"

    def test_no_chain_type_filter_when_omitted(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=[])
        repo = HicRepository(engine)
        repo.find_measurements()
        params = conn.execute.call_args[0][1]
        assert "chain_type" not in params


class TestListReferenceDocuments:
    def test_returns_distinct_documents(self):
        rows = [
            {"document_id": 1, "source_url": "https://doi.org/10.1/a", "plabdab_id": "X1"},
            {"document_id": 2, "source_url": "https://doi.org/10.1/b", "plabdab_id": "X2"},
        ]
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=rows)
        repo = HicRepository(engine)
        result = repo.list_reference_documents()
        assert result == rows
        sql_text = str(conn.execute.call_args[0][0])
        assert "DISTINCT" in sql_text
        assert "JOIN documents" in sql_text

    def test_applies_same_filters_as_find_measurements(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=[])
        repo = HicRepository(engine)
        repo.list_reference_documents(plabdab_id="X1", chain_type="VHH", nanobody_name="Nb")
        params = conn.execute.call_args[0][1]
        assert params["plabdab_id"] == "X1"
        assert params["chain_type"] == "VHH"
        assert params["name"] == "%Nb%"

    def test_no_filters_returns_all(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=[])
        repo = HicRepository(engine)
        repo.list_reference_documents()
        sql_text = str(conn.execute.call_args[0][0])
        assert "WHERE TRUE" in sql_text


class TestListProcessedPapers:
    """list_processed_papers must show every resolved paper's link
    regardless of extraction outcome — unlike list_reference_documents,
    which only shows papers with actual hic_measurements rows."""

    def test_returns_all_statuses_not_just_extracted(self):
        rows = [
            {"plabdab_id": "X1", "status": "no_fulltext", "source_url": "https://doi.org/10.1/a"},
            {"plabdab_id": "X2", "status": "irrelevant", "source_url": "https://doi.org/10.1/b"},
        ]
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=rows)
        repo = HicRepository(engine)
        result = repo.list_processed_papers()
        assert result == rows
        sql_text = str(conn.execute.call_args[0][0])
        assert "JOIN documents" in sql_text
        assert "hic_measurements" not in sql_text

    def test_rejects_invalid_status(self):
        engine, _ = _mock_engine_with_mappings(mapping_fetchall_value=[])
        repo = HicRepository(engine)
        with pytest.raises(ValueError):
            repo.list_processed_papers(status="bogus")

    def test_filters_by_valid_status(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=[])
        repo = HicRepository(engine)
        repo.list_processed_papers(status="no_fulltext")
        params = conn.execute.call_args[0][1]
        assert params["status"] == "no_fulltext"

    def test_filters_by_chain_type(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=[])
        repo = HicRepository(engine)
        repo.list_processed_papers(chain_type="VNAR")
        params = conn.execute.call_args[0][1]
        assert params["chain_type"] == "VNAR"

    def test_applies_limit(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchall_value=[])
        repo = HicRepository(engine)
        repo.list_processed_papers(limit=7)
        params = conn.execute.call_args[0][1]
        assert params["limit"] == 7


class TestGetNanobody:
    def test_returns_none_when_missing(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchone_value=None)
        repo = HicRepository(engine)
        assert repo.get_nanobody("missing") is None

    def test_returns_mapped_row(self):
        row = {"plabdab_id": "X1", "name": "Nb1", "source_type": "doi"}
        engine, conn = _mock_engine_with_mappings(mapping_fetchone_value=row)
        repo = HicRepository(engine)
        assert repo.get_nanobody("X1") == row


class TestHicMiningJobs:
    def test_create_job_serializes_args(self):
        engine, conn = _mock_engine_returning()
        repo = HicRepository(engine)
        repo.create_job("hic_abc", pid=123, args={"limit": 5}, log_path="/tmp/x.log")
        params = conn.execute.call_args[0][1]
        assert params["job_id"] == "hic_abc"
        assert params["pid"] == 123
        assert json.loads(params["args"]) == {"limit": 5}

    def test_update_job_status_rejects_invalid_status(self):
        engine, _ = _mock_engine_returning()
        repo = HicRepository(engine)
        with pytest.raises(ValueError):
            repo.update_job_status("hic_abc", "bogus")

    def test_update_job_status_valid(self):
        engine, conn = _mock_engine_returning()
        repo = HicRepository(engine)
        repo.update_job_status("hic_abc", "completed")
        params = conn.execute.call_args[0][1]
        assert params["status"] == "completed"

    def test_get_job_returns_none_when_missing(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchone_value=None)
        repo = HicRepository(engine)
        assert repo.get_job("nope") is None

    def test_get_job_returns_mapped_row(self):
        row = {"job_id": "hic_abc", "status": "running", "pid": 123}
        engine, conn = _mock_engine_with_mappings(mapping_fetchone_value=row)
        repo = HicRepository(engine)
        assert repo.get_job("hic_abc") == row

    def test_get_running_job_returns_none_when_none_running(self):
        engine, conn = _mock_engine_with_mappings(mapping_fetchone_value=None)
        repo = HicRepository(engine)
        assert repo.get_running_job() is None

    def test_get_running_job_returns_row(self):
        row = {"job_id": "hic_abc", "status": "running"}
        engine, conn = _mock_engine_with_mappings(mapping_fetchone_value=row)
        repo = HicRepository(engine)
        assert repo.get_running_job() == row
