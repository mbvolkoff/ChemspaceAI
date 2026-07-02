#!/usr/bin/env python
# coding: utf-8
"""
Deterministic Workflow step executors for the HIC mining pipeline.

Each executor takes an ``agno.workflow.types.StepInput`` and returns a
``StepOutput``, per Agno's ``StepExecutor`` callable contract. Classify and
extract are also thin executors (not bare ``Step(agent=...)``) so MLflow
tracking (matching ``BaseAgentFactory._wrap_agent_with_tracking``) and
per-document ``knowledge_filters`` scoping can be applied around each
agent call.

Every executor updates ``processing_state`` for the current plabdab_id
before returning — this (not Agno's own workflow session db) is the
resumability mechanism: a killed/resumed batch run re-queries
``processing_state`` for pending entries rather than replaying Agno sessions.
"""

import logging
from typing import Dict, Optional

from agno.agent import Agent
from agno.knowledge.knowledge import Knowledge
from agno.workflow.types import StepInput, StepOutput
from pydantic import ValidationError

from cs_copilot.tracking.core import get_tracker

from .agents.prompts import PROMPT_VERSION
from .config import HicConfig
from .db.repository import HicRepository
from .extraction.chunking import chunk_text
from .extraction.pdf_extract import extract as extract_document
from .extraction.pdf_extract import extract_supplementary_texts
from .repair import HicExtractionError, validate_and_repair
from .schemas import ClassificationResult, PlabdabEntry, SourceId
from .sources.fulltext_fetch import fetch_fulltext as fetch_fulltext_source
from .sources.id_resolution import UnresolvableSourceError, resolve_source_id

logger = logging.getLogger(__name__)


class HicStepExecutors:
    """Bundles the pipeline's dependencies (config/store/knowledge/agents)
    behind closures usable as Agno Step executors."""

    def __init__(
        self,
        *,
        config: HicConfig,
        store: HicRepository,
        knowledge: Knowledge,
        classifier_agent: Agent,
        extractor_agent: Agent,
        entries_by_id: Dict[str, PlabdabEntry],
    ):
        self.config = config
        self.store = store
        self.knowledge = knowledge
        self.classifier_agent = classifier_agent
        self.extractor_agent = extractor_agent
        self.entries_by_id = entries_by_id

    # -- 1. load_entry ------------------------------------------------------

    def load_entry(self, step_input: StepInput) -> StepOutput:
        plabdab_id = step_input.get_input_as_string()
        entry = self.entries_by_id.get(plabdab_id)
        if entry is None:
            self.store.set_status(plabdab_id, "failed", error="plabdab_id not found in loaded CSV")
            return StepOutput(step_name="load_entry", success=False, stop=True, error="not_found")
        # Upsert the nanobody now (without a document_id yet) rather than
        # waiting for extract_measurements_step — chain_type/sequence/name
        # are known immediately from the CSV, and queries filtering by
        # chain_type (e.g. list_processed_papers) need this row to exist
        # from the very start, not only for entries that reach extraction.
        self.store.upsert_nanobody(entry)
        return StepOutput(step_name="load_entry", content=entry)

    # -- 2. resolve_source_id ------------------------------------------------

    def resolve_source_id_step(self, step_input: StepInput) -> StepOutput:
        entry: PlabdabEntry = step_input.previous_step_content
        try:
            source = resolve_source_id(
                entry,
                contact_email=self.config.contact_email,
                openalex_api_key=self.config.openalex_api_key,
                timeout_seconds=self.config.request_timeout_seconds,
                rate_limit_delay_seconds=self.config.rate_limit_delay_seconds,
            )
        except UnresolvableSourceError as exc:
            self.store.set_status(
                entry.plabdab_id, "failed", error=str(exc), increment_attempts=True
            )
            return StepOutput(
                step_name="resolve_source_id", success=False, stop=True, error=str(exc)
            )

        self.store.set_status(entry.plabdab_id, "resolved")
        return StepOutput(step_name="resolve_source_id", content=source)

    # -- 3. fetch_fulltext ----------------------------------------------------

    def fetch_fulltext_step(self, step_input: StepInput) -> StepOutput:
        entry: PlabdabEntry = step_input.get_step_content("load_entry")
        source: SourceId = step_input.previous_step_content

        result = fetch_fulltext_source(
            source,
            cache_dir=self.config.cache_dir,
            contact_email=self.config.contact_email,
            timeout_seconds=self.config.request_timeout_seconds,
        )
        document_id = self.store.upsert_document(
            source,
            oa_status=result.oa_status,
            fetched_path=str(result.fetched_path) if result.fetched_path else None,
        )

        supplementary_zip_path = (
            str(result.supplementary_zip_path) if result.supplementary_zip_path else None
        )

        if result.fetched_path is None:
            self.store.set_status(entry.plabdab_id, "no_fulltext", document_id=document_id)
            return StepOutput(
                step_name="fetch_fulltext",
                content={
                    "document_id": document_id,
                    "fetched_path": None,
                    "supplementary_zip_path": supplementary_zip_path,
                },
                stop=True,
                success=True,
            )

        self.store.set_status(entry.plabdab_id, "fetched", document_id=document_id)
        return StepOutput(
            step_name="fetch_fulltext",
            content={
                "document_id": document_id,
                "fetched_path": str(result.fetched_path),
                "supplementary_zip_path": supplementary_zip_path,
            },
        )

    # -- 4. extract_text_and_chunk ---------------------------------------------

    def extract_text_and_chunk_step(self, step_input: StepInput) -> StepOutput:
        from pathlib import Path

        entry: PlabdabEntry = step_input.get_step_content("load_entry")
        fetch_info = step_input.previous_step_content
        document_id = fetch_info["document_id"]
        fetched_path = Path(fetch_info["fetched_path"])

        doc = extract_document(fetched_path)
        combined = doc.combined_text()

        for i, chunk in enumerate(chunk_text(combined)):
            self.knowledge.add_content(
                text_content=chunk,
                metadata={
                    "document_id": str(document_id),
                    "plabdab_id": entry.plabdab_id,
                    "chunk_index": str(i),
                    "section": "main",
                },
            )

        supplementary_zip_path = fetch_info.get("supplementary_zip_path")
        if supplementary_zip_path:
            for si_index, si_text in enumerate(
                extract_supplementary_texts(Path(supplementary_zip_path))
            ):
                for i, chunk in enumerate(chunk_text(si_text)):
                    self.knowledge.add_content(
                        text_content=chunk,
                        metadata={
                            "document_id": str(document_id),
                            "plabdab_id": entry.plabdab_id,
                            "chunk_index": f"si{si_index}_{i}",
                            "section": "supplementary",
                        },
                    )

        return StepOutput(
            step_name="extract_text_and_chunk",
            content={"document_id": document_id, "text": combined},
        )

    # -- 5. classify_relevance --------------------------------------------------

    def classify_relevance_step(self, step_input: StepInput) -> StepOutput:
        entry: PlabdabEntry = step_input.get_step_content("load_entry")
        extracted = step_input.previous_step_content
        document_id = extracted["document_id"]

        prompt = (
            f"Title: {entry.reference_title}\nAuthors: {entry.reference_authors}\n\n"
            f"Document text follows (use search_knowledge for full context if needed):\n\n"
            f"{extracted['text'][:4000]}"
        )

        tracker = get_tracker()
        with tracker.track_agent_run(
            "hic_relevance_classifier",
            prompt,
            agent_type="hic_mining_classifier",
            run_name=f"classify_{entry.plabdab_id}",
        ):
            response = self.classifier_agent.run(
                prompt, knowledge_filters={"document_id": str(document_id)}
            )

        try:
            result = (
                response.content
                if isinstance(response.content, ClassificationResult)
                else ClassificationResult.model_validate(response.content)
            )
        except ValidationError as exc:
            logger.warning(f"{entry.plabdab_id}: classifier output failed validation: {exc}")
            self.store.set_status(entry.plabdab_id, "failed", error=f"classifier_validation: {exc}")
            return StepOutput(
                step_name="classify_relevance", success=False, stop=True, error=str(exc)
            )

        if not result.is_relevant:
            self.store.set_status(entry.plabdab_id, "irrelevant", document_id=document_id)
        else:
            self.store.set_status(entry.plabdab_id, "classified", document_id=document_id)

        return StepOutput(
            step_name="classify_relevance",
            content={
                "classification": result,
                "document_id": document_id,
                "text": extracted["text"],
            },
        )

    # -- Condition evaluator --------------------------------------------------

    @staticmethod
    def is_relevant(step_input: StepInput) -> bool:
        content = step_input.previous_step_content or {}
        classification: Optional[ClassificationResult] = content.get("classification")
        return bool(classification and classification.is_relevant)

    # -- 7. extract_measurements ------------------------------------------------

    def extract_measurements_step(self, step_input: StepInput) -> StepOutput:
        entry: PlabdabEntry = step_input.get_step_content("load_entry")
        classify_content = step_input.get_step_content("classify_relevance")
        document_id = classify_content["document_id"]
        text = classify_content["text"]

        prompt = (
            f"Nanobody (from PLAbDab): name={entry.definition or entry.plabdab_id}, "
            f"sequence={entry.sequence}\n\n"
            f"Document text follows (use search_knowledge for full context if needed):\n\n"
            f"{text[:6000]}"
        )

        try:
            extraction = validate_and_repair(
                self.extractor_agent,
                prompt,
                plabdab_id=entry.plabdab_id,
                max_attempts=self.config.max_repair_attempts,
            )
        except HicExtractionError as exc:
            self.store.set_status(
                entry.plabdab_id, "failed", error=str(exc), increment_attempts=True
            )
            return StepOutput(step_name="extract_measurements", success=False, error=str(exc))

        nanobody_id = self.store.upsert_nanobody(entry, document_id=document_id)
        inserted = self.store.upsert_measurements(
            extraction.measurements,
            nanobody_id=nanobody_id,
            document_id=document_id,
            model_id=self.extractor_agent.model.id,
            prompt_version=PROMPT_VERSION,
        )
        self.store.set_status(entry.plabdab_id, "extracted", document_id=document_id)

        return StepOutput(
            step_name="extract_measurements",
            content={"measurements_inserted": inserted},
        )
