#!/usr/bin/env python
# coding: utf-8
"""
Tests for the cscopilot-hic-mine CLI's chain_type filtering logic.
"""

from unittest.mock import MagicMock, patch

from cs_copilot.pipelines.hic_mining.cli import _run_dry_run
from cs_copilot.pipelines.hic_mining.schemas import PlabdabEntry
from cs_copilot.pipelines.hic_mining.sources.id_resolution import UnresolvableSourceError

fake_config = MagicMock(
    contact_email="test@example.com", request_timeout_seconds=30.0, rate_limit_delay_seconds=0.0
)


def _entry(plabdab_id: str, chain_type: str) -> PlabdabEntry:
    return PlabdabEntry(
        plabdab_id=plabdab_id,
        origin_db="GenBank",
        chain_type=chain_type,
        sequence="QVQ",
        reference_title="Some paper",
    )


class TestRunDryRunChainTypeFilter:
    def test_no_filter_checks_all_entries(self):
        entries = {"A1": _entry("A1", "VHH"), "A2": _entry("A2", "VNAR")}
        with patch("cs_copilot.pipelines.hic_mining.cli.resolve_source_id") as mock_resolve:
            mock_resolve.side_effect = UnresolvableSourceError("boom")
            with patch("builtins.print"):
                _run_dry_run(entries, config=fake_config, limit=None, chain_type=None)
        assert mock_resolve.call_count == 2

    def test_filters_to_matching_chain_type_only(self):
        entries = {
            "A1": _entry("A1", "VHH"),
            "A2": _entry("A2", "VNAR"),
            "A3": _entry("A3", "VNAR"),
        }
        with patch("cs_copilot.pipelines.hic_mining.cli.resolve_source_id") as mock_resolve:
            mock_resolve.side_effect = UnresolvableSourceError("boom")
            with patch("builtins.print"):
                _run_dry_run(entries, config=fake_config, limit=None, chain_type="VNAR")
        checked_ids = [call.args[0].plabdab_id for call in mock_resolve.call_args_list]
        assert checked_ids == ["A2", "A3"]

    def test_limit_applies_after_chain_type_filter(self):
        entries = {
            "A1": _entry("A1", "VNAR"),
            "A2": _entry("A2", "VHH"),
            "A3": _entry("A3", "VNAR"),
        }
        with patch("cs_copilot.pipelines.hic_mining.cli.resolve_source_id") as mock_resolve:
            mock_resolve.side_effect = UnresolvableSourceError("boom")
            with patch("builtins.print"):
                _run_dry_run(entries, config=fake_config, limit=1, chain_type="VNAR")
        assert mock_resolve.call_count == 1
