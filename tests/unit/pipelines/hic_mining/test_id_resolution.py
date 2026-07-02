#!/usr/bin/env python
# coding: utf-8
"""
Tests for OpenAlex title+author search based source-id resolution.
"""

from unittest.mock import Mock, patch

import pytest
import requests

from cs_copilot.pipelines.hic_mining.schemas import PlabdabEntry
from cs_copilot.pipelines.hic_mining.sources.id_resolution import (
    UnresolvableSourceError,
    _first_author_surname,
    _get_with_retry,
    _title_similarity,
    resolve_source_id,
)


def _entry(**overrides) -> PlabdabEntry:
    defaults = {
        "plabdab_id": "QGY73589",
        "origin_db": "GenBank",
        "chain_type": "VHH",
        "sequence": "QVQLQESGGG",
        "reference_title": "A nanobody targeting the LIN28:let-7 interaction fragment of TUT4",
        "reference_authors": "Yu,C.; Wang,L.; Rowe,R.G.",
    }
    defaults.update(overrides)
    return PlabdabEntry(**defaults)


def _openalex_response(results, status_code=200):
    resp = Mock()
    resp.status_code = status_code
    resp.raise_for_status = Mock()
    resp.json = Mock(return_value={"results": results})
    return resp


class TestTitleSimilarity:
    def test_identical_titles_score_high(self):
        assert _title_similarity("Nanobody HIC study", "Nanobody HIC study") == 1.0

    def test_unrelated_titles_score_low(self):
        assert _title_similarity("Nanobody HIC study", "Completely different topic here") < 0.2

    def test_empty_title_scores_zero(self):
        assert _title_similarity("", "Nanobody HIC study") == 0.0


class TestFirstAuthorSurname:
    def test_extracts_surname_from_semicolon_list(self):
        assert _first_author_surname("Yu,C.; Wang,L.") == "Yu"

    def test_returns_none_for_empty(self):
        assert _first_author_surname(None) is None
        assert _first_author_surname("") is None


class TestResolveSourceId:
    def test_raises_when_no_reference_title(self):
        entry = _entry(reference_title=None)
        with pytest.raises(UnresolvableSourceError):
            resolve_source_id(entry, contact_email="test@example.com")

    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.requests.get")
    def test_raises_when_no_results(self, mock_get):
        mock_get.return_value = _openalex_response([])
        entry = _entry()
        with pytest.raises(UnresolvableSourceError):
            resolve_source_id(entry, contact_email="test@example.com", rate_limit_delay_seconds=0)

    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.requests.get")
    def test_resolves_doi_from_best_match(self, mock_get):
        mock_get.return_value = _openalex_response(
            [
                {
                    "title": "A nanobody targeting the LIN28:let-7 interaction fragment of TUT4",
                    "doi": "https://doi.org/10.1000/xyz123",
                    "ids": {},
                    "authorships": [{"author": {"display_name": "Chuanqiao Yu"}}],
                    "open_access": {"oa_status": "gold"},
                    "best_oa_location": {"pdf_url": "https://example.com/paper.pdf"},
                }
            ]
        )
        entry = _entry()
        source = resolve_source_id(
            entry, contact_email="test@example.com", rate_limit_delay_seconds=0
        )

        assert source.source_type == "doi"
        assert source.doi == "10.1000/xyz123"
        assert source.oa_status == "gold"
        assert source.pdf_url == "https://example.com/paper.pdf"
        assert source.match_confidence > 0.6

    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.requests.get")
    def test_rejects_dissimilar_top_result(self, mock_get):
        mock_get.return_value = _openalex_response(
            [{"title": "Completely unrelated topic on quantum computing", "doi": None, "ids": {}}]
        )
        entry = _entry()
        with pytest.raises(UnresolvableSourceError):
            resolve_source_id(entry, contact_email="test@example.com", rate_limit_delay_seconds=0)

    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.requests.get")
    def test_falls_back_to_pmid_when_no_doi(self, mock_get):
        mock_get.return_value = _openalex_response(
            [
                {
                    "title": "A nanobody targeting the LIN28:let-7 interaction fragment of TUT4",
                    "doi": None,
                    "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/12345678"},
                    "authorships": [],
                    "open_access": {},
                    "best_oa_location": {},
                }
            ]
        )
        entry = _entry(reference_authors=None)
        source = resolve_source_id(
            entry, contact_email="test@example.com", rate_limit_delay_seconds=0
        )
        assert source.source_type == "pmid"
        assert source.pmid == "12345678"

    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.requests.get")
    def test_passes_api_key_param_when_provided(self, mock_get):
        mock_get.return_value = _openalex_response([])
        entry = _entry()
        with pytest.raises(UnresolvableSourceError):
            resolve_source_id(
                entry,
                contact_email="test@example.com",
                openalex_api_key="secret-key",
                rate_limit_delay_seconds=0,
            )
        params = mock_get.call_args.kwargs["params"]
        assert params["api_key"] == "secret-key"

    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.requests.get")
    def test_omits_api_key_param_when_not_provided(self, mock_get):
        mock_get.return_value = _openalex_response([])
        entry = _entry()
        with pytest.raises(UnresolvableSourceError):
            resolve_source_id(entry, contact_email="test@example.com", rate_limit_delay_seconds=0)
        params = mock_get.call_args.kwargs["params"]
        assert "api_key" not in params


class TestGetWithRetry:
    """Regression coverage: OpenAlex rate-limits anonymous requests with 503
    under load, and a single failed attempt shouldn't immediately mark an
    entry unresolvable."""

    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.time.sleep")
    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.requests.get")
    def test_returns_immediately_on_success(self, mock_get, mock_sleep):
        mock_get.return_value = _openalex_response([], status_code=200)
        response = _get_with_retry("http://x", params={}, timeout_seconds=5)
        assert response.status_code == 200
        assert mock_get.call_count == 1
        mock_sleep.assert_not_called()

    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.time.sleep")
    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.requests.get")
    def test_retries_on_503_then_succeeds(self, mock_get, mock_sleep):
        mock_get.side_effect = [
            _openalex_response([], status_code=503),
            _openalex_response([], status_code=503),
            _openalex_response([], status_code=200),
        ]
        response = _get_with_retry("http://x", params={}, timeout_seconds=5)
        assert response.status_code == 200
        assert mock_get.call_count == 3
        assert mock_sleep.call_count == 2

    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.time.sleep")
    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.requests.get")
    def test_raises_after_exhausting_retries(self, mock_get, mock_sleep):
        mock_get.return_value = _openalex_response([], status_code=503)
        with pytest.raises(requests.HTTPError):
            _get_with_retry("http://x", params={}, timeout_seconds=5)
        assert mock_get.call_count == 3

    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.time.sleep")
    @patch("cs_copilot.pipelines.hic_mining.sources.id_resolution.requests.get")
    def test_does_not_retry_non_retriable_status(self, mock_get, mock_sleep):
        mock_get.return_value = _openalex_response([], status_code=404)
        response = _get_with_retry("http://x", params={}, timeout_seconds=5)
        assert response.status_code == 404
        assert mock_get.call_count == 1
