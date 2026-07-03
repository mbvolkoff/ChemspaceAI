#!/usr/bin/env python
# coding: utf-8
"""
Tests for parsing the PLAbDab-nano bulk CSV.
"""

import csv
import gzip
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from cs_copilot.pipelines.hic_mining.sources.plabdab import (
    PlabdabDownloadError,
    PlabdabSchemaError,
    fetch_plabdab_csv,
    iter_plabdab_entries,
)

_HEADER = [
    "source",
    "model",
    "type",
    "cdr_lengths",
    "cdr_sequences",
    "sequence",
    "ID",
    "definition",
    "reference_authors",
    "reference_title",
    "organism",
    "update_date",
    "targets_mentioned",
]


def _write_csv(tmp_path: Path, rows) -> Path:
    path = tmp_path / "sample.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_HEADER)
        for row in rows:
            writer.writerow(row)
    return path


class TestIterPlabdabEntries:
    def test_parses_valid_row(self, tmp_path):
        row = [
            "GenBank",
            "QGY73589",
            "VHH",
            "8_7_12",
            "{}",
            "QVQLQESGGG",
            "QGY73589",
            "NanobodyNbR1A12",
            "Yu,C.",
            "A nanobody targeting TUT4",
            "synthetic construct",
            "27-FEB-2020",
            "TUT4",
        ]
        path = _write_csv(tmp_path, [row])
        entries = list(iter_plabdab_entries(path))
        assert len(entries) == 1
        assert entries[0].plabdab_id == "QGY73589"
        assert entries[0].origin_db == "GenBank"
        assert entries[0].sequence == "QVQLQESGGG"

    def test_skips_row_with_missing_sequence(self, tmp_path):
        row = ["GenBank", "X1", "VHH", "", "{}", "", "X1", "", "", "", "", "", ""]
        path = _write_csv(tmp_path, [row])
        entries = list(iter_plabdab_entries(path))
        assert entries == []

    def test_skips_row_with_unknown_source_db(self, tmp_path):
        row = ["SomeOtherDb", "X1", "VHH", "", "{}", "QVQ", "X1", "", "", "", "", "", ""]
        path = _write_csv(tmp_path, [row])
        entries = list(iter_plabdab_entries(path))
        assert entries == []

    def test_raises_on_missing_required_columns(self, tmp_path):
        path = tmp_path / "bad.csv"
        path.write_text("source,sequence\nGenBank,QVQ\n")
        with pytest.raises(PlabdabSchemaError):
            list(iter_plabdab_entries(path))


class TestFetchPlabdabCsv:
    """Regression coverage for a real production incident: the PLAbDab server
    advertises Content-Encoding: gzip on a text/csv resource, so `requests`
    transparently decompresses the response before we ever see .content —
    the file is NOT still gzip-compressed by the time we get it, even though
    the URL ends in .csv.gz. Code that assumed it always needed a manual
    gzip.open() step crashed with gzip.BadGzipFile on the (correctly)
    already-decompressed CSV text."""

    def test_raises_clear_error_on_genuinely_broken_response(self, tmp_path):
        fake_response = MagicMock()
        fake_response.raise_for_status.return_value = None
        fake_response.content = b"sorry, access denied by proxy"
        fake_response.headers = {"content-type": "text/html"}

        with patch(
            "cs_copilot.pipelines.hic_mining.sources.plabdab.requests.get",
            return_value=fake_response,
        ):
            with pytest.raises(PlabdabDownloadError, match="neither gzip data nor"):
                fetch_plabdab_csv(tmp_path, "all")

    def test_succeeds_when_requests_already_transparently_decompressed(self, tmp_path):
        # Reproduces the actual incident: server sets Content-Encoding: gzip
        # on a text/csv response; requests/urllib3 auto-decodes it, so
        # .content is already plain CSV text, not gzip bytes.
        csv_bytes = b"source,model,type,cdr_lengths,cdr_sequences,sequence,ID,definition,reference_authors,reference_title,organism,update_date,targets_mentioned\nGenBank,X1,VHH,,,QVQ,X1,,,,,,\n"

        fake_response = MagicMock()
        fake_response.raise_for_status.return_value = None
        fake_response.content = csv_bytes
        fake_response.headers = {"content-type": "text/csv; charset=utf-8"}

        with patch(
            "cs_copilot.pipelines.hic_mining.sources.plabdab.requests.get",
            return_value=fake_response,
        ):
            path = fetch_plabdab_csv(tmp_path, "all")

        assert path.exists()
        assert path.read_bytes() == csv_bytes

    def test_succeeds_on_real_gzip_response(self, tmp_path):
        csv_bytes = b"source,model,type,cdr_lengths,cdr_sequences,sequence,ID,definition,reference_authors,reference_title,organism,update_date,targets_mentioned\n"
        gz_bytes = gzip.compress(csv_bytes)

        fake_response = MagicMock()
        fake_response.raise_for_status.return_value = None
        fake_response.content = gz_bytes

        with patch(
            "cs_copilot.pipelines.hic_mining.sources.plabdab.requests.get",
            return_value=fake_response,
        ):
            path = fetch_plabdab_csv(tmp_path, "all")

        assert path.exists()
        assert path.read_bytes() == csv_bytes

    def test_uses_cache_without_network_call(self, tmp_path):
        cached = tmp_path / "all_sequences.csv"
        cached.write_text("cached content")

        with patch("cs_copilot.pipelines.hic_mining.sources.plabdab.requests.get") as mock_get:
            path = fetch_plabdab_csv(tmp_path, "all")

        mock_get.assert_not_called()
        assert path == cached

    def test_ignores_and_replaces_empty_stale_cache_file(self, tmp_path):
        # Regression test for a real incident: an older buggy version of
        # this function could crash mid-write and leave a 0-byte cache
        # file behind. A later, fixed run must not trust that empty file —
        # it should detect it's corrupt and re-download.
        stale = tmp_path / "all_sequences.csv"
        stale.write_bytes(b"")
        assert stale.stat().st_size == 0

        csv_bytes = b"source,model,type,cdr_lengths,cdr_sequences,sequence,ID,definition,reference_authors,reference_title,organism,update_date,targets_mentioned\n"
        fake_response = MagicMock()
        fake_response.raise_for_status.return_value = None
        fake_response.content = csv_bytes
        fake_response.headers = {"content-type": "text/csv; charset=utf-8"}

        with patch(
            "cs_copilot.pipelines.hic_mining.sources.plabdab.requests.get",
            return_value=fake_response,
        ) as mock_get:
            path = fetch_plabdab_csv(tmp_path, "all")

        mock_get.assert_called_once()
        assert path.stat().st_size > 0
        assert path.read_bytes() == csv_bytes

    def test_never_leaves_truncated_file_on_gzip_decode_failure(self, tmp_path):
        # The old implementation opened csv_path for writing (truncating it
        # to 0 bytes) *before* the lazy gzip decode raised BadGzipFile,
        # leaving an empty file that a later run would then trust as valid
        # cache. The fixed version must not create csv_path at all if
        # decoding fails.
        fake_response = MagicMock()
        fake_response.raise_for_status.return_value = None
        fake_response.content = b"\x1f\x8bnot actually valid gzip past the magic bytes"
        fake_response.headers = {"content-type": "application/gzip"}

        with patch(
            "cs_copilot.pipelines.hic_mining.sources.plabdab.requests.get",
            return_value=fake_response,
        ):
            with pytest.raises(Exception):  # noqa: B017 - any decode failure, gzip's own error type
                fetch_plabdab_csv(tmp_path, "all")

        assert not (tmp_path / "all_sequences.csv").exists()
