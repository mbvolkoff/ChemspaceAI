#!/usr/bin/env python
# coding: utf-8
"""
Tests for document text/table extraction (pypdf-first, pdfplumber-for-tables,
plus Europe PMC XML parsing).
"""

import zipfile
from pathlib import Path

import pytest

from cs_copilot.pipelines.hic_mining.extraction.pdf_extract import (
    extract,
    extract_supplementary_texts,
)


def _make_pdf_with_text(path: Path, text: str) -> None:
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path))
    c.drawString(72, 720, text)
    c.save()


class TestExtractXml(object):
    def test_extracts_plain_text_from_xml(self, tmp_path):
        xml_path = tmp_path / "doc.xml"
        xml_path.write_text(
            "<article><body><p>Retention time was 12.4 min on a Butyl-NPR column.</p></body></article>"
        )
        result = extract(xml_path)
        assert "Retention time was 12.4 min" in result.text
        assert result.tables == []

    def test_falls_back_on_malformed_xml(self, tmp_path):
        xml_path = tmp_path / "bad.xml"
        xml_path.write_text("<article><body>unterminated tag <p>text")
        result = extract(xml_path)
        assert "text" in result.text


class TestExtractPdf:
    def test_extracts_text_from_generated_pdf(self, tmp_path):
        pdf_path = tmp_path / "doc.pdf"
        _make_pdf_with_text(pdf_path, "HIC retention volume was 8.2 mL")
        result = extract(pdf_path)
        assert "HIC retention volume" in result.text

    def test_unsupported_extension_raises(self, tmp_path):
        bad_path = tmp_path / "doc.txt"
        bad_path.write_text("hello")
        with pytest.raises(ValueError):
            extract(bad_path)


class TestExtractSupplementaryTexts:
    """Regression coverage for a real production gap: the pipeline never
    fetched supplementary materials at all, even though HIC numbers
    frequently live in SI rather than the main article body."""

    def test_extracts_text_from_pdf_entries_only(self, tmp_path):
        pdf_path = tmp_path / "si.pdf"
        _make_pdf_with_text(pdf_path, "Table S1: retention time 9.9 min")

        zip_path = tmp_path / "suppl.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(pdf_path, arcname="si.pdf")
            zf.writestr("figure1.jpg", b"not a real image, just bytes")

        texts = list(extract_supplementary_texts(zip_path))

        assert len(texts) == 1
        assert "retention time 9.9 min" in texts[0]

    def test_empty_zip_yields_nothing(self, tmp_path):
        zip_path = tmp_path / "empty.zip"
        with zipfile.ZipFile(zip_path, "w"):
            pass
        assert list(extract_supplementary_texts(zip_path)) == []

    def test_zip_with_only_images_yields_nothing(self, tmp_path):
        zip_path = tmp_path / "images_only.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("fig1.jpg", b"fake")
            zf.writestr("fig2.gif", b"fake")
        assert list(extract_supplementary_texts(zip_path)) == []

    def test_invalid_zip_yields_nothing_not_raises(self, tmp_path):
        bad_zip = tmp_path / "not_a_zip.zip"
        bad_zip.write_bytes(b"this is definitely not a zip file")
        assert list(extract_supplementary_texts(bad_zip)) == []

    def test_one_bad_pdf_does_not_block_others(self, tmp_path):
        good_pdf = tmp_path / "good.pdf"
        _make_pdf_with_text(good_pdf, "HIC score was 2.1")

        zip_path = tmp_path / "mixed.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("corrupt.pdf", b"not a real pdf")
            zf.write(good_pdf, arcname="good.pdf")

        texts = list(extract_supplementary_texts(zip_path))
        assert any("HIC score was 2.1" in t for t in texts)


class TestCombinedText:
    def test_appends_table_appendix_when_tables_present(self):
        from cs_copilot.pipelines.hic_mining.extraction.pdf_extract import (
            ExtractedDoc,
            ExtractedTable,
        )

        doc = ExtractedDoc(
            text="Body text here.",
            tables=[
                ExtractedTable(location="Table 1 (page 2)", rows=[["Nb", "RT"], ["Nb1", "12.4"]])
            ],
        )
        combined = doc.combined_text()
        assert "Body text here." in combined
        assert "TABLES" in combined
        assert "Nb1 | 12.4" in combined

    def test_no_appendix_when_no_tables(self):
        from cs_copilot.pipelines.hic_mining.extraction.pdf_extract import ExtractedDoc

        doc = ExtractedDoc(text="Just text.", tables=[])
        assert doc.combined_text() == "Just text."
