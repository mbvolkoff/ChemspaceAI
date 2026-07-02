#!/usr/bin/env python
# coding: utf-8
"""
Relevance-classifier agent: cheap first-pass call deciding whether a
document concerns HIC/developability/purification before the more
expensive extractor agent runs.
"""

from agno.agent import Agent
from agno.knowledge.knowledge import Knowledge
from agno.models.base import Model

from ..schemas import ClassificationResult
from .prompts import CLASSIFIER_INSTRUCTIONS


def build_classifier_agent(model: Model, knowledge: Knowledge) -> Agent:
    """Build the classifier Agent.

    use_json_mode is derived from the model itself
    (``not model.supports_native_structured_outputs``) rather than hardcoded
    for DeepSeek, so swapping to a future self-hosted OpenAI-compatible
    model is a config-only change with no code path to update here.
    """
    return Agent(
        name="hic_relevance_classifier",
        model=model,
        output_schema=ClassificationResult,
        use_json_mode=not model.supports_native_structured_outputs,
        knowledge=knowledge,
        search_knowledge=True,
        instructions=[CLASSIFIER_INSTRUCTIONS],
        markdown=False,
    )
