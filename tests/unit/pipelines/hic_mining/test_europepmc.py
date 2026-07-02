#!/usr/bin/env python
# coding: utf-8
"""
Tests for Europe PMC full-text and supplementary-materials fetching.
"""

from unittest.mock import Mock, patch

from cs_copilot.pipelines.hic_mining.sources.europepmc import (
    fetch_fulltext_xml,
    fetch_supplementary_files,
)


def _response(status_code=200, content=b"", text=""):
    resp = Mock()
    resp.status_code = status_code
    resp.content = content
    resp.text = text
    resp.raise_for_status = Mock()
    return resp


class TestFetchFulltextXml:
    def test_returns_none_without_pmcid_or_pmid(self):
        assert fetch_fulltext_xml() is None

    @patch("cs_copilot.pipelines.hic_mining.sources.europepmc.requests.get")
    def test_returns_none_on_404(self, mock_get):
        mock_get.return_value = _response(status_code=404)
        assert fetch_fulltext_xml(pmcid="PMC123") is None

    @patch("cs_copilot.pipelines.hic_mining.sources.europepmc.requests.get")
    def test_uses_pmc_source_for_pmcid(self, mock_get):
        mock_get.return_value = _response(text="<article/>")
        fetch_fulltext_xml(pmcid="PMC123")
        url = mock_get.call_args[0][0]
        assert "/PMC/PMC123/fullTextXML" in url

    @patch("cs_copilot.pipelines.hic_mining.sources.europepmc.requests.get")
    def test_uses_med_source_for_pmid(self, mock_get):
        mock_get.return_value = _response(text="<article/>")
        fetch_fulltext_xml(pmid="999")
        url = mock_get.call_args[0][0]
        assert "/MED/999/fullTextXML" in url


class TestFetchSupplementaryFiles:
    """The endpoint pattern here was verified empirically against the real
    API — it's /{id}/supplementaryFiles with NO source prefix, unlike
    fullTextXML's /{source}/{id}/... (confirmed by testing against a real
    PMC article known to have hasSuppl=Y before writing this code)."""

    @patch("cs_copilot.pipelines.hic_mining.sources.europepmc.requests.get")
    def test_returns_none_on_404(self, mock_get):
        mock_get.return_value = _response(status_code=404)
        assert fetch_supplementary_files("PMC123") is None

    @patch("cs_copilot.pipelines.hic_mining.sources.europepmc.requests.get")
    def test_returns_zip_bytes_on_success(self, mock_get):
        mock_get.return_value = _response(content=b"PK\x03\x04fakezipbytes")
        result = fetch_supplementary_files("PMC123")
        assert result == b"PK\x03\x04fakezipbytes"

    @patch("cs_copilot.pipelines.hic_mining.sources.europepmc.requests.get")
    def test_url_has_no_source_prefix(self, mock_get):
        mock_get.return_value = _response(content=b"data")
        fetch_supplementary_files("PMC123")
        url = mock_get.call_args[0][0]
        assert url.endswith("/PMC123/supplementaryFiles")
        assert "/PMC/PMC123/" not in url

    @patch("cs_copilot.pipelines.hic_mining.sources.europepmc.requests.get")
    def test_adds_pmc_prefix_if_missing(self, mock_get):
        mock_get.return_value = _response(content=b"data")
        fetch_supplementary_files("123")
        url = mock_get.call_args[0][0]
        assert url.endswith("/PMC123/supplementaryFiles")
