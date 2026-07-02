#!/usr/bin/env python
# coding: utf-8
"""
Chunk extracted document text for embedding into the Knowledge/PgVector
store used by the extractor agent's agentic RAG search.
"""

from typing import List

_DEFAULT_CHUNK_SIZE = 1500
_DEFAULT_OVERLAP = 200


def chunk_text(
    text: str, *, chunk_size: int = _DEFAULT_CHUNK_SIZE, overlap: int = _DEFAULT_OVERLAP
) -> List[str]:
    """Split text into overlapping character-based chunks.

    Character-based (not token-based) chunking keeps this dependency-free;
    chunk_size/overlap are generous enough for DeepSeek's context window
    given a handful of chunks are retrieved per query, not the whole document.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks
