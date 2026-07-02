#!/usr/bin/env python
# coding: utf-8
"""Tests for QSARIA publication report exports."""

import json
import zipfile
from pathlib import Path

from cs_copilot.agents.prompts import QSAR_REPORT_INSTRUCTIONS
from cs_copilot.agents.qsar_report_payload import (
    add_paragraph_block,
    add_section,
    init_report_payload,
)
from cs_copilot.storage import S3
from cs_copilot.tools.reporting.qsar_reporting_toolkit import (
    QSARReportingToolkit,
    attach_latest_publication_report_to_model,
)


class DummyAgent:
    def __init__(self):
        self.session_state = {}


def _payload():
    payload = init_report_payload(
        report_type="qsaria_publication",
        title="Merck HIC VHH Publication Report",
        intro="This report predicts HIC retention time from VHH sequences.",
        metadata={"model_id": "hic_vhh_model"},
    )
    for title in (
        "Introduction",
        "Materials and Methods",
        "Results",
        "Discussion",
        "Conclusion",
        "Reproducibility",
        "Artifacts",
    ):
        section = add_section(payload, title=title)
        add_paragraph_block(section, title="", text=f"{title} content.")
    return payload


def _reset_storage(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    original_prefix = S3.prefix
    S3.prefix = "sessions/test-qsaria"
    return original_prefix


def test_export_publication_report_bundle_writes_session_files(monkeypatch, tmp_path):
    original_prefix = _reset_storage(monkeypatch, tmp_path)
    try:
        agent = DummyAgent()
        result = QSARReportingToolkit().export_publication_report_bundle(
            payload=_payload(),
            report_id="merck_hic_report",
            agent=agent,
        )
    finally:
        S3.prefix = original_prefix

    files = result["session_files"]
    assert set(files) == {"markdown", "latex", "notebook", "payload", "manifest", "zip"}
    assert "workflows/test-qsaria/reports/qsaria_publication/merck_hic_report" in files["markdown"]
    for path in files.values():
        assert Path(path).exists()

    assert "Materials and Methods" in Path(files["markdown"]).read_text()
    assert "\\begin{document}" in Path(files["latex"]).read_text()
    assert json.loads(Path(files["notebook"]).read_text())["nbformat"] == 4
    assert json.loads(Path(files["payload"]).read_text())["title"] == "Merck HIC VHH Publication Report"
    assert json.loads(Path(files["manifest"]).read_text())["report_id"] == "merck_hic_report"
    with zipfile.ZipFile(files["zip"]) as archive:
        assert {
            "report.md",
            "report.tex",
            "report.ipynb",
            "report.payload.json",
            "artifact_manifest.json",
        }.issubset(set(archive.namelist()))
    assert agent.session_state["qsar_report"]["last_result"]["publication_bundle"]["report_id"] == "merck_hic_report"


def test_legacy_latex_export_routes_publication_payload_to_bundle(monkeypatch, tmp_path):
    original_prefix = _reset_storage(monkeypatch, tmp_path)
    try:
        agent = DummyAgent()
        result = QSARReportingToolkit().export_qsar_latex_report(
            payload=_payload() | {"report_type": "publication"},
            basename="publication_redirect",
            agent=agent,
        )
    finally:
        S3.prefix = original_prefix

    assert result["exported"] is True
    assert set(result["session_files"]) == {"markdown", "latex", "notebook", "payload", "manifest", "zip"}
    assert result["report_id"] == "publication_redirect"


def test_late_attach_publication_report_to_model_updates_metadata(monkeypatch, tmp_path):
    original_prefix = _reset_storage(monkeypatch, tmp_path)
    try:
        agent = DummyAgent()
        QSARReportingToolkit().export_publication_report_bundle(
            payload=_payload(),
            report_id="merck_hic_report",
            agent=agent,
        )
        model_root = tmp_path / "data" / "model_assets" / "internal" / "hic_model"
        metadata_path = model_root / "metadata.json"
        metadata_path.parent.mkdir(parents=True)
        metadata_path.write_text(json.dumps({"model_id": "hic_model", "artifacts": {}}, indent=2))

        result = attach_latest_publication_report_to_model(
            agent=agent,
            model_id="hic_model",
            model_root=str(model_root),
            metadata_path=str(metadata_path),
        )
    finally:
        S3.prefix = original_prefix

    assert result["attached"] is True
    report_dir = model_root / "artifacts" / "reports" / "merck_hic_report"
    assert (report_dir / "report.md").exists()
    assert (report_dir / "report.tex").exists()
    assert (report_dir / "report.ipynb").exists()
    assert (report_dir / "report.payload.json").exists()
    assert (report_dir / "artifact_manifest.json").exists()
    assert (report_dir / "publication_report_bundle.zip").exists()

    metadata = json.loads(metadata_path.read_text())
    latest = metadata["reports"]["latest_publication_report"]
    assert latest["report_id"] == "merck_hic_report"
    assert latest["files"]["markdown"] == "artifacts/reports/merck_hic_report/report.md"
    assert metadata["artifacts"]["publication_reports"]["zip"].endswith(
        "publication_report_bundle.zip"
    )


def test_qsar_report_prompt_requires_publication_export_and_no_invented_citations():
    instructions = "\n".join(QSAR_REPORT_INSTRUCTIONS)

    assert "Introduction`, `Materials and Methods`, `Results`, `Discussion`, `Conclusion`, `Reproducibility`, `Artifacts`" in instructions
    assert "PUBLICATION_CONTEXT_PACKET" in instructions
    assert "call `fetch_publication_context_url` first" in instructions
    assert "do not fabricate literature background" in instructions
    assert "call `export_publication_report_bundle` before the final answer" in instructions
    assert "do not call `build_prediction_report_payload`, `export_qsar_latex_report`" in instructions
    assert "`report.payload.json` and `artifact_manifest.json`" in instructions
    assert "data/model_assets/internal/<model_id>/artifacts/reports/<report_id>/" in instructions


def test_qsar_reporting_toolkit_registers_url_context_fetcher():
    toolkit = QSARReportingToolkit()

    assert callable(toolkit.fetch_publication_context_url)
