#!/usr/bin/env python
# coding: utf-8
"""
Agno Workflow definition for the HIC mining pipeline.

Run once per PLAbDab entry (``workflow.run(input=plabdab_id,
session_id=f"hic-mining-{plabdab_id}")``) so Agno's own session db gives
per-entry step-level replay/debugging, while Postgres ``processing_state``
(not Agno's session db) is the batch-level resumability source of truth —
see steps.py.
"""

from typing import Dict

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.knowledge.knowledge import Knowledge
from agno.models.base import Model
from agno.workflow.condition import Condition
from agno.workflow.step import Step
from agno.workflow.workflow import Workflow

from .agents.classifier import build_classifier_agent
from .agents.extractor import build_extractor_agent
from .config import HicConfig
from .db.repository import HicRepository
from .schemas import PlabdabEntry
from .steps import HicStepExecutors

WORKFLOW_SESSION_DB_PATH = "data/hic_mining_workflow.db"


def build_hic_mining_workflow(
    *,
    config: HicConfig,
    store: HicRepository,
    knowledge: Knowledge,
    model: Model,
    entries_by_id: Dict[str, PlabdabEntry],
) -> Workflow:
    """Build the per-entry HIC mining Workflow."""
    classifier_agent: Agent = build_classifier_agent(model, knowledge)
    extractor_agent: Agent = build_extractor_agent(model, knowledge)

    executors = HicStepExecutors(
        config=config,
        store=store,
        knowledge=knowledge,
        classifier_agent=classifier_agent,
        extractor_agent=extractor_agent,
        entries_by_id=entries_by_id,
    )

    return Workflow(
        name="hic_mining",
        db=SqliteDb(db_file=WORKFLOW_SESSION_DB_PATH),
        store_events=True,
        steps=[
            Step(name="load_entry", executor=executors.load_entry),
            Step(name="resolve_source_id", executor=executors.resolve_source_id_step),
            Step(name="fetch_fulltext", executor=executors.fetch_fulltext_step),
            Step(name="extract_text_and_chunk", executor=executors.extract_text_and_chunk_step),
            Step(name="classify_relevance", executor=executors.classify_relevance_step),
            Condition(
                name="if_relevant",
                description="Only run the (expensive) measurement extraction on documents "
                "the classifier marked as relevant to HIC/developability/purification.",
                evaluator=executors.is_relevant,
                steps=[
                    Step(name="extract_measurements", executor=executors.extract_measurements_step)
                ],
            ),
        ],
    )
