#!/usr/bin/env python
# coding: utf-8
"""
Tests for HicStepExecutors — the deterministic Workflow step executors.

Regression coverage in particular for a real incident: extract_text_and_chunk_step
called agno's Knowledge.add_content() with a keyword argument (content=) that
doesn't exist on the real method (it's text_content=) — nothing caught this
until it crashed every entry in a live mining run. These tests call the real
Knowledge.add_content signature via a strict Mock(spec=Knowledge) so a wrong
kwarg name fails the test instead of silently passing with a permissive Mock.
"""

from pathlib import Path
from unittest.mock import MagicMock, Mock

from agno.knowledge.knowledge import Knowledge
from agno.workflow.types import StepInput, StepOutput

from cs_copilot.pipelines.hic_mining.schemas import PlabdabEntry
from cs_copilot.pipelines.hic_mining.steps import HicStepExecutors


def _entry(plabdab_id="X1") -> PlabdabEntry:
    return PlabdabEntry(
        plabdab_id=plabdab_id,
        origin_db="GenBank",
        chain_type="VHH",
        sequence="QVQ",
        definition="Nb1",
        reference_title="Some paper",
    )


def _executors(**overrides):
    defaults = {
        "config": MagicMock(cache_dir=Path("/tmp"), max_repair_attempts=2),
        "store": MagicMock(),
        "knowledge": Mock(spec=Knowledge),
        "classifier_agent": MagicMock(),
        "extractor_agent": MagicMock(),
        "entries_by_id": {"X1": _entry("X1")},
    }
    defaults.update(overrides)
    return HicStepExecutors(**defaults)


class TestLoadEntry:
    def test_returns_entry_content_when_found(self):
        executors = _executors()
        step_input = StepInput(input="X1")
        result = executors.load_entry(step_input)
        assert result.content.plabdab_id == "X1"
        assert result.success is not False

    def test_marks_failed_when_not_found(self):
        executors = _executors()
        step_input = StepInput(input="UNKNOWN")
        result = executors.load_entry(step_input)
        assert result.success is False
        assert result.stop is True
        executors.store.set_status.assert_called_once()
        assert executors.store.set_status.call_args[0][1] == "failed"

    def test_upserts_nanobody_immediately_so_chain_type_is_queryable_early(self):
        # Regression test: chain_type is known from the CSV at load time, but
        # nanobody rows used to only be created in extract_measurements_step
        # (after classification+extraction succeeded) — meaning list_processed_papers'
        # chain_type filter silently excluded every still-in-progress entry.
        executors = _executors()
        step_input = StepInput(input="X1")
        executors.load_entry(step_input)
        executors.store.upsert_nanobody.assert_called_once()
        called_entry = executors.store.upsert_nanobody.call_args[0][0]
        assert called_entry.plabdab_id == "X1"
        assert called_entry.chain_type == "VHH"


class TestExtractTextAndChunkStep:
    """Regression test for the Knowledge.add_content(content=...) bug —
    Mock(spec=Knowledge) raises TypeError on an unexpected kwarg, exactly
    like the real method would, so this fails loudly if the wrong param
    name is used again."""

    def test_calls_add_content_with_correct_kwarg_names(self, tmp_path):
        pdf_path = tmp_path / "doc.xml"
        pdf_path.write_text("<article><body><p>Retention time 12.4 min.</p></body></article>")

        executors = _executors()
        step_input = StepInput(
            previous_step_outputs={
                "load_entry": StepOutput(step_name="load_entry", content=_entry("X1")),
                "fetch_fulltext": StepOutput(
                    step_name="fetch_fulltext",
                    content={"document_id": 42, "fetched_path": str(pdf_path)},
                ),
            }
        )
        step_input.previous_step_content = {"document_id": 42, "fetched_path": str(pdf_path)}

        result = executors.extract_text_and_chunk_step(step_input)

        executors.knowledge.add_content.assert_called()
        for call in executors.knowledge.add_content.call_args_list:
            assert "text_content" in call.kwargs
            assert "content" not in call.kwargs
            assert call.kwargs["metadata"]["document_id"] == "42"
            assert call.kwargs["metadata"]["plabdab_id"] == "X1"
        assert result.content["document_id"] == 42
        assert "Retention time" in result.content["text"]


class TestIsRelevant:
    def test_true_when_classification_relevant(self):
        from cs_copilot.pipelines.hic_mining.schemas import ClassificationResult

        step_input = StepInput()
        step_input.previous_step_content = {
            "classification": ClassificationResult(is_relevant=True, reason="x")
        }
        assert HicStepExecutors.is_relevant(step_input) is True

    def test_false_when_no_classification(self):
        step_input = StepInput()
        step_input.previous_step_content = {}
        assert HicStepExecutors.is_relevant(step_input) is False
