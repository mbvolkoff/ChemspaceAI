#!/usr/bin/env python
# coding: utf-8
"""
Tests for full-text (+ supplementary materials) fetch orchestration.
"""

from unittest.mock import patch

from cs_copilot.pipelines.hic_mining.schemas import SourceId
from cs_copilot.pipelines.hic_mining.sources.fulltext_fetch import fetch_fulltext


def _source(**overrides) -> SourceId:
    defaults = {
        "source_type": "pmcid",
        "value": "PMC123",
        "pmcid": "PMC123",
        "match_confidence": 0.9,
    }
    defaults.update(overrides)
    return SourceId(**defaults)


class TestFetchFulltextSupplementary:
    def test_attaches_supplementary_zip_path_when_available(self, tmp_path):
        source = _source()
        with (
            patch(
                "cs_copilot.pipelines.hic_mining.sources.fulltext_fetch.europepmc.fetch_supplementary_files",
                return_value=b"PK\x03\x04fakezip",
            ),
            patch(
                "cs_copilot.pipelines.hic_mining.sources.fulltext_fetch.europepmc.fetch_fulltext_xml",
                return_value="<article><body>text</body></article>",
            ),
        ):
            result = fetch_fulltext(source, cache_dir=tmp_path, contact_email="test@example.com")

        assert result.content_type == "xml"
        assert result.supplementary_zip_path is not None
        assert result.supplementary_zip_path.read_bytes() == b"PK\x03\x04fakezip"

    def test_no_supplementary_path_when_none_available(self, tmp_path):
        source = _source()
        with (
            patch(
                "cs_copilot.pipelines.hic_mining.sources.fulltext_fetch.europepmc.fetch_supplementary_files",
                return_value=None,
            ),
            patch(
                "cs_copilot.pipelines.hic_mining.sources.fulltext_fetch.europepmc.fetch_fulltext_xml",
                return_value="<article/>",
            ),
        ):
            result = fetch_fulltext(source, cache_dir=tmp_path, contact_email="test@example.com")

        assert result.supplementary_zip_path is None

    def test_no_supplementary_fetch_without_pmcid(self, tmp_path):
        source = _source(source_type="doi", value="10.1/x", pmcid=None, doi="10.1/x")
        with (
            patch(
                "cs_copilot.pipelines.hic_mining.sources.fulltext_fetch.europepmc.fetch_supplementary_files"
            ) as mock_suppl,
            patch(
                "cs_copilot.pipelines.hic_mining.sources.fulltext_fetch.europepmc.fetch_fulltext_xml",
                return_value=None,
            ),
            patch(
                "cs_copilot.pipelines.hic_mining.sources.fulltext_fetch.unpaywall.find_oa_pdf_url",
                return_value=None,
            ),
        ):
            fetch_fulltext(source, cache_dir=tmp_path, contact_email="test@example.com")

        mock_suppl.assert_not_called()

    def test_supplementary_fetch_failure_does_not_block_main_fetch(self, tmp_path):
        import requests

        source = _source()
        with (
            patch(
                "cs_copilot.pipelines.hic_mining.sources.fulltext_fetch.europepmc.fetch_supplementary_files",
                side_effect=requests.RequestException("boom"),
            ),
            patch(
                "cs_copilot.pipelines.hic_mining.sources.fulltext_fetch.europepmc.fetch_fulltext_xml",
                return_value="<article/>",
            ),
        ):
            result = fetch_fulltext(source, cache_dir=tmp_path, contact_email="test@example.com")

        assert result.content_type == "xml"
        assert result.supplementary_zip_path is None
