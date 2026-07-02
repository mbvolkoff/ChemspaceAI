#!/usr/bin/env python
# coding: utf-8
"""
Measurement-extractor agent: runs only on documents the classifier marks
relevant, using agentic RAG to search HIC-relevant chunks of long papers
instead of stuffing the whole document into the prompt.
"""

from agno.agent import Agent
from agno.knowledge.knowledge import Knowledge
from agno.models.base import Model

from ..schemas import HICMeasurementExtraction
from .prompts import EXTRACTOR_INSTRUCTIONS


def build_extractor_agent(model: Model, knowledge: Knowledge) -> Agent:
    return Agent(
        name="hic_measurement_extractor",
        model=model,
        output_schema=HICMeasurementExtraction,
        use_json_mode=not model.supports_native_structured_outputs,
        knowledge=knowledge,
        search_knowledge=True,
        instructions=[EXTRACTOR_INSTRUCTIONS],
        markdown=False,
    )
