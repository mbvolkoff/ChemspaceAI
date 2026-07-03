#!/usr/bin/env python
# coding: utf-8
"""
Pydantic schemas for the HIC mining pipeline: PLAbDab entries, resolved
source identifiers, and the two LLM-facing structured outputs
(ClassificationResult, HICMeasurementExtraction).

Every numeric field in HICMeasurement is nullable and carries a paired unit
field; every measurement carries provenance (source_snippet + location) and
a confidence, so extracted values are never trusted blind.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class PlabdabEntry(BaseModel):
    """A single row from the PLAbDab-nano bulk CSV (all_sequences.csv.gz).

    Field names follow the *confirmed* real CSV header:
    source,model,type,cdr_lengths,cdr_sequences,sequence,ID,definition,
    reference_authors,reference_title,organism,update_date,targets_mentioned
    """

    plabdab_id: str  # == ID / model (GenBank-style accession, e.g. "QGY73589")
    origin_db: Literal["GenBank", "SAbDab", "TheraSAbDab"]
    chain_type: str  # VHH / VNAR / VHH/sdAb
    sequence: str
    definition: Optional[str] = None
    reference_authors: Optional[str] = None
    reference_title: Optional[str] = None
    organism: Optional[str] = None
    update_date: Optional[str] = None
    targets_mentioned: Optional[str] = None


class SourceId(BaseModel):
    """A resolved literature identifier for a PLAbDab entry's source paper.

    Resolved via OpenAlex title+author search (id_resolution.py) since the
    bulk CSV has no embedded DOI/PMID/patent number. ``source_type`` keeps
    'patent' as a valid value for forward-compatibility, but no v1 code path
    produces it (no patent-sourced entries exist in the current bulk export).
    """

    source_type: Literal["doi", "pmid", "pmcid", "patent", "unknown"]
    value: str
    doi: Optional[str] = None
    pmid: Optional[str] = None
    pmcid: Optional[str] = None
    oa_status: Optional[str] = None
    pdf_url: Optional[str] = None
    match_confidence: float = Field(ge=0, le=1)


class ClassificationResult(BaseModel):
    """Output schema for the relevance-classifier agent."""

    is_relevant: bool
    topics: List[Literal["hic", "developability", "purification"]] = Field(default_factory=list)
    reason: str


class HICMeasurement(BaseModel):
    """A single extracted chromatography measurement, with provenance."""

    nanobody_name: Optional[str] = None
    nanobody_sequence: Optional[str] = None
    retention_time: Optional[float] = None
    retention_time_unit: Optional[str] = None
    retention_volume: Optional[float] = None
    retention_volume_unit: Optional[str] = None
    hic_score: Optional[float] = None
    hic_score_unit: Optional[str] = None
    column_type: Optional[str] = None
    salt_type: Optional[str] = None
    salt_concentration: Optional[float] = None
    salt_concentration_unit: Optional[str] = None
    ph: Optional[float] = None
    gradient: Optional[str] = None
    source_snippet: str
    location: Optional[str] = None
    confidence: float = Field(ge=0, le=1)


class HICMeasurementExtraction(BaseModel):
    """Output schema for the extractor agent."""

    measurements: List[HICMeasurement] = Field(default_factory=list)
    extraction_notes: Optional[str] = None
