#!/usr/bin/env python
# coding: utf-8
"""
Tests for the extraction repair loop (Pydantic validation failure ->
corrective re-run -> bounded retry -> HicExtractionError).
"""

from unittest.mock import Mock

import pytest

from cs_copilot.pipelines.hic_mining.repair import HicExtractionError, validate_and_repair
from cs_copilot.pipelines.hic_mining.schemas import HICMeasurementExtraction


def _mock_agent(*content_sequence):
    agent = Mock()
    responses = []
    for content in content_sequence:
        response = Mock()
        response.content = content
        responses.append(response)
    agent.run = Mock(side_effect=responses)
    return agent


class TestValidateAndRepair:
    def test_returns_immediately_on_valid_first_response(self):
        agent = _mock_agent({"measurements": [], "extraction_notes": None})
        result = validate_and_repair(agent, "prompt", plabdab_id="X1", max_attempts=2)
        assert isinstance(result, HICMeasurementExtraction)
        assert agent.run.call_count == 1

    def test_accepts_already_typed_content(self):
        typed = HICMeasurementExtraction(measurements=[])
        agent = _mock_agent(typed)
        result = validate_and_repair(agent, "prompt", plabdab_id="X1", max_attempts=2)
        assert result is typed
        assert agent.run.call_count == 1

    def test_repairs_after_one_invalid_response(self):
        invalid = {
            "measurements": [{"confidence": 5.0, "source_snippet": "x"}]
        }  # confidence out of bounds
        valid = {"measurements": [{"confidence": 0.9, "source_snippet": "x"}]}
        agent = _mock_agent(invalid, valid)

        result = validate_and_repair(agent, "prompt", plabdab_id="X1", max_attempts=2)

        assert agent.run.call_count == 2
        assert len(result.measurements) == 1
        # second call's prompt must include the validation error, not just the original prompt
        second_call_prompt = agent.run.call_args_list[1][0][0]
        assert "failed validation" in second_call_prompt

    def test_raises_after_exhausting_attempts(self):
        invalid = {"measurements": [{"confidence": 5.0, "source_snippet": "x"}]}
        agent = _mock_agent(invalid, invalid)

        with pytest.raises(HicExtractionError):
            validate_and_repair(agent, "prompt", plabdab_id="X1", max_attempts=2)

        assert agent.run.call_count == 2
