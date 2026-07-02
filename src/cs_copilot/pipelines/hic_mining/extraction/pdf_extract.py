#!/usr/bin/env python
# coding: utf-8
"""
Extract text from fetched documents.

Strategy: pypdf first for plain prose (fast, already a repo dependency),
pdfplumber additionally for table extraction — HIC numbers frequently live
in tables/SI rather than body text, and pdfplumber reconstructs table
structure far better than pypdf's linear text extraction. Europe PMC XML is
parsed directly (no PDF layer needed — its structure is already clean).
"""

import logging
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List
from xml.etree import ElementTree

logger = logging.getLogger(__name__)

# Europe PMC's supplementaryFiles zip mixes figure images (jpg/gif/png/tiff)
# in with actual document files — only these extensions carry extractable text.
_SUPPLEMENTARY_TEXT_EXTENSIONS = {".pdf"}


@dataclass
class ExtractedTable:
    location: str  # e.g. "Table 2 (page 5)"
    rows: List[List[str]] = field(default_factory=list)

    def as_text(self) -> str:
        return "\n".join(" | ".join(cell or "" for cell in row) for row in self.rows)


@dataclass
class ExtractedDoc:
    text: str
    tables: List[ExtractedTable] = field(default_factory=list)

    def combined_text(self) -> str:
        """Body text followed by a structured tables appendix, for prompt context."""
        if not self.tables:
            return self.text
        appendix = "\n\n".join(f"[{t.location}]\n{t.as_text()}" for t in self.tables)
        return f"{self.text}\n\n--- TABLES ---\n\n{appendix}"


def extract(path: Path) -> ExtractedDoc:
    """Extract text (+ tables, for PDFs) from a cached document."""
    if path.suffix == ".xml":
        return _extract_xml(path)
    if path.suffix == ".pdf":
        return _extract_pdf(path)
    raise ValueError(f"Unsupported document type for extraction: {path}")


def _extract_xml(path: Path) -> ExtractedDoc:
    """Extract plain text from a Europe PMC fullTextXML document."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        root = ElementTree.fromstring(raw)
        text = " ".join(t.strip() for t in root.itertext() if t and t.strip())
    except ElementTree.ParseError:
        logger.warning(f"Failed to parse XML {path}; falling back to raw-tag-strip")
        text = re.sub(r"<[^>]+>", " ", raw)
    text = re.sub(r"\s+", " ", text).strip()
    return ExtractedDoc(text=text, tables=[])


def _extract_pdf(path: Path) -> ExtractedDoc:
    import pypdf

    reader = pypdf.PdfReader(str(path))
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text:
            text_parts.append(page_text)
    text = "\n".join(text_parts)

    tables = _extract_pdf_tables(path)
    return ExtractedDoc(text=text, tables=tables)


def extract_supplementary_texts(zip_path: Path) -> Iterator[str]:
    """Extract text (body + tables) from every PDF inside a supplementary
    materials zip (as returned by europepmc.fetch_supplementary_files).

    Non-PDF entries (figure images, etc.) are skipped — there's nothing to
    extract text from. Each yielded string is one supplementary file's
    combined_text(), matching the shape used for the main article.
    """
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = [
                n for n in zf.namelist() if Path(n).suffix.lower() in _SUPPLEMENTARY_TEXT_EXTENSIONS
            ]
            for name in names:
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(zf.read(name))
                    tmp_path = Path(tmp.name)
                try:
                    yield extract(tmp_path).combined_text()
                except Exception as exc:  # noqa: BLE001 - one bad SI file must not fail the entry
                    logger.warning(
                        f"Failed to extract supplementary file {name} from {zip_path}: {exc}"
                    )
                finally:
                    tmp_path.unlink(missing_ok=True)
    except zipfile.BadZipFile:
        logger.warning(f"Supplementary materials at {zip_path} is not a valid zip; skipping")


def _extract_pdf_tables(path: Path) -> List[ExtractedTable]:
    try:
        import pdfplumber
    except ImportError:
        logger.warning("pdfplumber not installed; skipping table extraction (uv sync --extra hic)")
        return []

    tables: List[ExtractedTable] = []
    with pdfplumber.open(str(path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            for table_num, raw_table in enumerate(page.extract_tables() or [], start=1):
                if not raw_table:
                    continue
                rows = [[cell or "" for cell in row] for row in raw_table]
                tables.append(
                    ExtractedTable(location=f"Table {table_num} (page {page_num})", rows=rows)
                )
    return tables
