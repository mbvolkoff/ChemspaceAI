#!/usr/bin/env python
# coding: utf-8
"""
Tests for HIC mining pipeline Pydantic schemas.
"""

import pytest
from pydantic import ValidationError

from cs_copilot.pipelines.hic_mining.schemas import (
    ClassificationResult,
    HICMeasurement,
    HICMeasurementExtraction,
    PlabdabEntry,
    SourceId,
)


class TestClassificationResult:
    def test_valid_construction(self):
        result = ClassificationResult(
            is_relevant=True, topics=["hic"], reason="discusses HIC retention"
        )
        assert result.is_relevant is True
        assert result.topics == ["hic"]

    def test_defaults_to_empty_topics(self):
        result = ClassificationResult(is_relevant=False, reason="not relevant")
        assert result.topics == []

    def test_rejects_invalid_topic(self):
        with pytest.raises(ValidationError):
            ClassificationResult(is_relevant=True, topics=["not_a_real_topic"], reason="x")


class TestHICMeasurement:
    def test_requires_source_snippet_and_confidence(self):
        with pytest.raises(ValidationError):
            HICMeasurement()

    def test_all_numeric_fields_nullable(self):
        m = HICMeasurement(source_snippet="quoted text", confidence=0.9)
        assert m.retention_time is None
        assert m.hic_score is None
        assert m.salt_concentration is None

    @pytest.mark.parametrize("confidence", [-0.1, 1.1])
    def test_rejects_confidence_out_of_bounds(self, confidence):
        with pytest.raises(ValidationError):
            HICMeasurement(source_snippet="x", confidence=confidence)

    def test_round_trip(self):
        m = HICMeasurement(
            source_snippet="Retention time was 12.4 min",
            confidence=0.85,
            retention_time=12.4,
            retention_time_unit="min",
        )
        dumped = m.model_dump()
        restored = HICMeasurement.model_validate(dumped)
        assert restored == m


class TestHICMeasurementExtraction:
    def test_defaults_to_empty_measurements(self):
        extraction = HICMeasurementExtraction()
        assert extraction.measurements == []

    def test_validates_nested_measurements(self):
        with pytest.raises(ValidationError):
            HICMeasurementExtraction(measurements=[{"confidence": 2.0, "source_snippet": "x"}])


class TestPlabdabEntry:
    def test_rejects_unknown_origin_db(self):
        with pytest.raises(ValidationError):
            PlabdabEntry(plabdab_id="X1", origin_db="Unknown", chain_type="VHH", sequence="QVQ")

    def test_minimal_valid_entry(self):
        entry = PlabdabEntry(plabdab_id="X1", origin_db="GenBank", chain_type="VHH", sequence="QVQ")
        assert entry.plabdab_id == "X1"


class TestSourceId:
    def test_match_confidence_bounds(self):
        with pytest.raises(ValidationError):
            SourceId(source_type="doi", value="10.1/x", match_confidence=1.5)

    def test_valid_source_id(self):
        source = SourceId(source_type="doi", value="10.1234/x", match_confidence=0.9)
        assert source.source_type == "doi"
