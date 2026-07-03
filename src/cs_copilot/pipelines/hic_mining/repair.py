#!/usr/bin/env python
# coding: utf-8
"""
Repair loop: if the extractor's structured output fails Pydantic validation,
feed the error back for a bounded number of corrective re-runs before
marking the entry failed. Distinct from Agno's ``Step(max_retries=...)``,
which retries on step-execution exceptions (e.g. network errors) — this is
purely for schema-validation failures.
"""

import logging

from agno.agent import Agent
from pydantic import ValidationError

from cs_copilot.tracking.core import get_tracker

from .agents.prompts import EXTRACTOR_REPAIR_INSTRUCTIONS, PROMPT_VERSION
from .schemas import HICMeasurementExtraction

logger = logging.getLogger(__name__)


class HicExtractionError(Exception):
    """Raised when extraction fails validation after all repair attempts."""


def validate_and_repair(
    extractor_agent: Agent,
    prompt: str,
    *,
    plabdab_id: str,
    max_attempts: int = 2,
) -> HICMeasurementExtraction:
    """Run the extractor agent, retrying on Pydantic validation failure.

    The original prompt is reused verbatim on every attempt; only the
    validation-error text plus a "fix only invalid fields" instruction is
    appended on repair attempts, keeping repair calls cheap and focused
    rather than a full re-extraction.
    """
    tracker = get_tracker()
    last_error: str = ""
    current_prompt = prompt

    for attempt in range(max_attempts):
        if attempt > 0:
            current_prompt = (
                f"{prompt}\n\n"
                f"Your previous response failed validation with these errors:\n{last_error}\n\n"
                f"{EXTRACTOR_REPAIR_INSTRUCTIONS}"
            )

        with tracker.track_agent_run(
            "hic_measurement_extractor",
            current_prompt,
            agent_type="hic_mining_extractor",
            run_name=f"extract_{plabdab_id}_attempt{attempt}",
        ):
            response = extractor_agent.run(current_prompt)

        content = response.content
        try:
            if isinstance(content, HICMeasurementExtraction):
                return content
            return HICMeasurementExtraction.model_validate(content)
        except ValidationError as exc:
            last_error = str(exc)
            logger.warning(
                f"{plabdab_id}: extraction validation failed on attempt {attempt + 1}/{max_attempts}: {exc}"
            )

    raise HicExtractionError(
        f"{plabdab_id}: extraction failed validation after {max_attempts} attempts: {last_error}"
    )


__all__ = ["validate_and_repair", "HicExtractionError", "PROMPT_VERSION"]
