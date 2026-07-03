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
from cs_copilot.tools.reporting.qsar_latex import render_report_payload_to_latex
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


def _payload_with_figures(tmp_path):
    payload = _payload()
    plot_a = tmp_path / "parity_random.png"
    plot_b = tmp_path / "parity_scaffold.png"
    plot_a.write_bytes(b"plot-a")
    plot_b.write_bytes(b"plot-b")
    payload["sections"][2]["blocks"].append(
        {
            "type": "figure_grid",
            "title": "Parity plots",
            "caption": "Parity plots for the selected QSAR model.",
            "items": [
                {"path": str(plot_a), "caption": "Random split 80/20"},
                {"path": str(plot_b), "caption": "Balanced scaffold split"},
            ],
        }
    )
    return payload


def _reset_storage(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    original_prefix = S3.prefix
    S3.prefix = "sessions/test-qsaria"
    return original_prefix


def test_publication_latex_renderer_accepts_agent_markdown_and_unicode():
    payload = init_report_payload(
        report_type="qsaria_publication",
        title="PXR QSAR Publication Report",
        intro="Agent generated publication report.",
        metadata={"generated_date": "20260702"},
    )
    section = add_section(payload, title="Results")
    add_paragraph_block(
        section,
        title="",
        text=(
            "### Validation gates\n\n"
            "La dispersion est ≤ 0,5 et ΔR² ≥ −0,1.\n\n"
            "| Porte | Statut |\n"
            "|---|---|\n"
            "| Hardest Split Gate | ❌ FAIL |\n"
            "| Robustness Gap Gate | ✅ PASS |\n\n"
            "- `data/model_assets/internal/model_1`\n"
            "- **Morgan Count** reste premier.\n\n"
            "<file>/app/.files/qsar_curation/bundle.zip</file>"
        ),
    )
    add_paragraph_block(
        section,
        title="",
        text=("### Direct table\n\n" "| A | B |\n" "|---|---|\n" "| a | b |"),
    )
    add_paragraph_block(
        section,
        title="",
        text=(
            "### Domaines d'applicabilité\n\n"
            "Ce détail opérationnel ne doit pas gonfler le papier.\n\n"
            "| Seuil | Valeur |\n"
            "|---|---|\n"
            "| in_domain | 0,33 |\n\n"
            "### Évaluation de gouvernance\n\n"
            "Cette table détaillée doit rester hors du LaTeX compact.\n\n"
            "| Porte | Statut |\n"
            "|---|---|\n"
            "| Hardest split | FAIL |"
        ),
    )
    section["blocks"].append(
        {
            "type": "table",
            "title": "Performance table",
            "caption": "Performances des modèles candidats LightGBM.",
            "label": "tab:performance metrics",
            "columns": [
                "Candidat",
                "Représentation",
                "R² aléatoire",
                "RMSE aléatoire",
                "MAE aléatoire",
                "R² scaffold",
                "RMSE scaffold",
                "MAE scaffold",
            ],
            "rows": [
                [
                    "Morgan Count",
                    "Morgan count fingerprints",
                    "0,574",
                    "0,747",
                    "0,548",
                    "0,532",
                    "0,723",
                    "0,548",
                ]
            ],
        }
    )

    latex = render_report_payload_to_latex(payload)

    assert r"\date{2 juillet 2026}" in latex
    assert r"\section*{Introduction}" in latex
    assert r"\subsection*{Validation gates}" in latex
    assert "###" not in latex
    assert "| Porte |" not in latex
    assert "Ce détail opérationnel" not in latex
    assert "Évaluation de gouvernance" not in latex
    assert "Hardest split" not in latex
    assert "✅" not in latex
    assert "❌" not in latex
    assert r"\begin{longtable}" in latex
    assert r"\caption{Direct table}\label{tab:Direct-table}\\" in latex
    assert r"\(\leq\)" in latex
    assert r"\(\Delta\)R\textsuperscript{2}" in latex
    assert r"\(\geq\) -0,1" in latex
    assert r"\textcolor{red!70!black}{FAIL}" in latex
    assert r"\textcolor{green!50!black}{PASS}" in latex
    assert r"\path{data/model_assets/internal/model_1}" in latex
    assert r"\textbf{Morgan Count}" in latex
    assert r"\path{/app/.files/qsar_curation/bundle.zip}" in latex
    assert r"\begingroup" in latex
    assert r"\small" in latex
    assert r"\setlength{\tabcolsep}{1pt}" in latex
    assert r"\begin{longtable}{@{}L{0.13\textwidth}L{0.18\textwidth}" in latex
    assert (
        r"\caption{Performances des modèles candidats LightGBM.}\label{tab:performance-metrics}\\"
        in latex
    )


def test_publication_latex_renderer_uses_report_language_for_babel_and_date():
    payload = init_report_payload(
        report_type="qsaria_publication",
        title="QSARIA Workflow Report — PXR Challenge",
        intro="",
        metadata={"generated_date": "20260702_140301", "language": "en"},
    )
    for title in ("Introduction", "Materials and Methods", "Results", "Discussion", "Conclusion"):
        section = add_section(payload, title=title)
        add_paragraph_block(section, title="", text=f"{title} content.")

    latex = render_report_payload_to_latex(payload)

    assert r"\usepackage[english]{babel}" in latex
    assert r"\usepackage[french]{babel}" not in latex
    assert r"\date{2 July 2026 at 14:03}" in latex
    assert "juillet" not in latex


def test_append_report_section_accepts_markdown_content_blocks():
    payload = init_report_payload(
        report_type="qsaria_publication",
        title="PXR QSAR Publication Report",
        intro="Agent generated publication report.",
        metadata={},
    )

    QSARReportingToolkit().append_qsar_report_section(
        payload=payload,
        section_title="Results",
        blocks=[
            {
                "type": "markdown",
                "content": "### Split analysis\n\nMorgan count reste le meilleur candidat.",
            },
            {
                "content": "Bloc sans type mais avec contenu textuel.",
            },
        ],
    )

    blocks = payload["sections"][0]["blocks"]
    assert [block["type"] for block in blocks] == ["paragraph", "paragraph"]
    latex = render_report_payload_to_latex(payload)
    assert "Morgan count reste le meilleur candidat" in latex
    assert "Bloc sans type mais avec contenu textuel" in latex


def test_publication_export_rebuilds_empty_payload_from_markdown(monkeypatch, tmp_path):
    original_prefix = _reset_storage(monkeypatch, tmp_path)
    payload = init_report_payload(
        report_type="publication",
        title="PXR QSAR Publication Report",
        intro="Payload intro.",
        metadata={"model_id": "pxr_model"},
    )
    add_section(payload, title="Results")
    markdown = (
        "# PXR QSAR Publication Report\n\n"
        "## Introduction\n\n"
        "Contexte scientifique PXR.\n\n"
        "## Results\n\n"
        "Morgan count reste le meilleur candidat.\n"
    )
    try:
        result = QSARReportingToolkit().export_publication_report_bundle(
            payload=payload,
            report_markdown=markdown,
            report_id="pxr_report",
            agent=DummyAgent(),
        )
    finally:
        S3.prefix = original_prefix

    latex = Path(result["session_files"]["latex"]).read_text()
    exported_payload = json.loads(Path(result["session_files"]["payload"]).read_text())
    assert "Morgan count reste le meilleur candidat" in latex
    assert exported_payload["sections"][0]["blocks"]


def test_publication_export_rebuilds_malformed_tables_from_markdown(monkeypatch, tmp_path):
    original_prefix = _reset_storage(monkeypatch, tmp_path)
    plot = tmp_path / "parity_random.png"
    plot.write_bytes(b"plot")
    payload = init_report_payload(
        report_type="qsaria_publication",
        title="PXR QSAR Publication Report",
        intro="Payload intro.",
        metadata={"model_id": "pxr_model"},
    )
    results = add_section(payload, title="Results")
    results["blocks"].append(
        {
            "type": "table",
            "columns": [],
            "rows": [["Morgan count", "0.574"], ["RDKit all", "0.565"]],
        }
    )
    results["blocks"].append(
        {
            "type": "figure_grid",
            "items": [{"path": str(plot), "caption": "Random split parity plot"}],
        }
    )
    markdown = (
        "# PXR QSAR Publication Report\n\n"
        "## Introduction\n\n"
        "Challenge PXR.\n\n"
        "## Results\n\n"
        "| Model | Random R² |\n"
        "|---|---|\n"
        "| Morgan count | 0.574 |\n"
        "| RDKit all | 0.565 |\n"
        "*Table 1. Metrics.*\n"
    )
    try:
        result = QSARReportingToolkit().export_publication_report_bundle(
            payload=payload,
            report_markdown=markdown,
            report_id="pxr_report",
            agent=DummyAgent(),
        )
    finally:
        S3.prefix = original_prefix

    latex = Path(result["session_files"]["latex"]).read_text()
    assert r"\section*{Introduction}" in latex
    assert "Aucune colonne disponible" not in latex
    assert "Model" in latex
    assert r"\caption{Table 1. Metrics.}" in latex
    assert r"\includegraphics" in latex
    assert "figures/01_parity_random.png" in result["session_files"]["figures"]


def test_publication_export_uses_markdown_table_over_empty_payload_table(monkeypatch, tmp_path):
    original_prefix = _reset_storage(monkeypatch, tmp_path)
    payload = init_report_payload(
        report_type="qsaria_publication",
        title="Merck HIC VHH Publication Report",
        intro="",
        metadata={"model_id": "hic_vhh"},
    )
    results = add_section(payload, title="Results")
    results["blocks"].append(
        {
            "type": "table",
            "caption": (
                "Table 1. Test set performance metrics for HIC retention time prediction "
                "across feature type and model architecture combinations."
            ),
            "label": "tab:results",
            "columns": [],
            "rows": [],
        }
    )
    markdown = (
        "# Merck HIC VHH Publication Report\n\n"
        "## Results\n\n"
        "Table 1 presents the test set metrics for each combination.\n\n"
        "**Table 1.** Test set performance metrics for HIC retention time prediction.\n\n"
        "| Features | Backend | RMSE (min) | MAE (min) | R² | Train Duration |\n"
        "|---|---|---:|---:|---:|---:|\n"
        "| 3D (25 desc3d_) | LightGBM | 1.122 | 1.095 | −0.048 | 1.16 s |\n"
        "| **3D (25 desc3d_)** | **TabICL** | **0.810** | **0.612** | "
        "**+0.535** | **3.13 s** |\n"
        "| 1D (88 desc1d_) | LightGBM | 3.051 | 2.796 | −0.329 | 0.17 s |\n"
        "| 1D (88 desc1d_) | TabICL | 1.819 | 1.532 | −6.404 | 3.15 s |\n"
    )
    try:
        result = QSARReportingToolkit().export_publication_report_bundle(
            payload=payload,
            report_markdown=markdown,
            report_id="hic_report",
            agent=DummyAgent(),
        )
    finally:
        S3.prefix = original_prefix

    exported_payload = json.loads(Path(result["session_files"]["payload"]).read_text())
    table = exported_payload["sections"][0]["blocks"][1]
    latex = Path(result["session_files"]["latex"]).read_text()
    assert table["columns"] == [
        "Features",
        "Backend",
        "RMSE (min)",
        "MAE (min)",
        "R²",
        "Train Duration",
    ]
    assert table["rows"][1][1] == "**TabICL**"
    assert "Aucune colonne disponible" not in latex
    assert "Aucune donnee disponible" not in latex
    assert "Features & Backend & RMSE" in latex
    assert r"\textbf{TabICL}" in latex


def test_publication_export_repairs_agent_payload_regressions(monkeypatch, tmp_path):
    original_prefix = _reset_storage(monkeypatch, tmp_path)
    payload = init_report_payload(
        report_type="publication",
        title="PXR QSAR Publication Report",
        intro="Scientific PXR framing.",
        metadata={"language": "english"},
    )
    methods = add_section(payload, title="Materials and Methods")
    add_paragraph_block(
        methods,
        title="",
        text=(
            "LightGBM was trained under the standard QSAR protocol. "
            "In-domain and edge-domain thresholds were estimated from nearest-neighbor Tanimoto similarity."
        ),
    )
    results = add_section(payload, title="Results")
    results["blocks"].append(
        {
            "type": "table",
            "columns": [],
            "rows": [
                ["Metric", "Random Split", "Scaffold Split"],
                ["R²", "0.591", "0.484"],
            ],
            "caption": "Table 1. Test-set performance.",
            "label": "tab:performance",
        }
    )
    conclusion = add_section(payload, title="Conclusion")
    add_paragraph_block(
        conclusion,
        title="",
        text=(
            "The RDKit All model was the best performer. "
            "Future work should consider hyperparameter optimization and graph neural networks.\n\n"
            "## References\n\n"
            "[1] PXR reference."
        ),
    )

    try:
        result = QSARReportingToolkit().export_publication_report_bundle(
            payload=payload,
            report_id="pxr_report",
            agent=DummyAgent(),
        )
    finally:
        S3.prefix = original_prefix

    exported_payload = json.loads(Path(result["session_files"]["payload"]).read_text())
    markdown = Path(result["session_files"]["markdown"]).read_text()
    latex = Path(result["session_files"]["latex"]).read_text()
    assert exported_payload["metadata"]["generated_date"]
    assert exported_payload["sections"][1]["blocks"][0]["columns"] == [
        "Metric",
        "Random Split",
        "Scaffold Split",
    ]
    assert r"\date{}" not in latex
    assert "Aucune colonne disponible" not in latex
    assert "Metric" in latex
    assert "In-domain" not in latex
    assert "edge-domain" not in latex
    assert "Future work" not in latex
    assert "hyperparameter optimization" not in latex
    assert "graph neural" not in latex
    assert r"\section*{References}" in latex
    assert r"\subsection*{References}" not in latex
    assert "| Metric | Random Split | Scaffold Split |" in markdown


def test_publication_export_removes_activity_cliffs_and_governance(monkeypatch, tmp_path):
    original_prefix = _reset_storage(monkeypatch, tmp_path)
    payload = init_report_payload(
        report_type="qsaria_publication",
        title="PXR QSAR Publication Report",
        intro="Activity Cliffs should not appear. Scientific framing stays.",
        metadata={"model_id": "pxr_model"},
    )
    discussion = add_section(payload, title="Discussion")
    add_paragraph_block(discussion, title="", text="**Governance status.** workflow_demo details.")
    markdown = (
        "# PXR QSAR Publication Report\n\n"
        "## Introduction\n\n"
        "Scientific framing stays. SALI details should not.\n\n"
        "## Materials and Methods\n\n"
        "**Activity Cliffs Analysis.** Structure-Activity Landscape Index diagnostics.\n\n"
        "### Applicability Domain\n\n"
        "The applicability domain used hybrid_morgan_domain and out-of-domain thresholds.\n\n"
        "**Model Training.** LightGBM was trained on curated structures.\n\n"
        "## Discussion\n\n"
        "**Governance status.** workflow_demo details.\n\n"
        "The model remains useful for exploratory ranking.\n"
        "The model has been registered with `workflow_demo` status.\n"
    )
    try:
        result = QSARReportingToolkit().export_publication_report_bundle(
            payload=payload,
            report_markdown=markdown,
            report_id="pxr_report",
            agent=DummyAgent(),
        )
    finally:
        S3.prefix = original_prefix

    exported_markdown = Path(result["session_files"]["markdown"]).read_text()
    latex = Path(result["session_files"]["latex"]).read_text()
    for text in (exported_markdown, latex):
        assert "Activity Cliffs" not in text
        assert "Structure-Activity Landscape Index" not in text
        assert "SALI" not in text
        assert "Governance" not in text
        assert "workflow_demo" not in text
        assert "registered with" not in text
        assert "Applicability Domain" not in text
        assert "applicability domain" not in text
        assert "hybrid_morgan_domain" not in text
        assert "out-of-domain" not in text
        assert "Scientific framing stays" in text
        assert "LightGBM was trained" in text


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
    assert (
        json.loads(Path(files["payload"]).read_text())["title"]
        == "Merck HIC VHH Publication Report"
    )
    assert json.loads(Path(files["manifest"]).read_text())["report_id"] == "merck_hic_report"
    with zipfile.ZipFile(files["zip"]) as archive:
        assert {
            "report.md",
            "report.tex",
            "report.ipynb",
            "report.payload.json",
            "artifact_manifest.json",
        }.issubset(set(archive.namelist()))
    assert (
        agent.session_state["qsar_report"]["last_result"]["publication_bundle"]["report_id"]
        == "merck_hic_report"
    )


def test_publication_latex_renderer_skips_appendix_like_sections():
    payload = _payload()
    generated_files = add_section(payload, title="6. Artefacts et fichiers générés")
    add_paragraph_block(
        generated_files, title="", text="Ce bloc ne doit pas apparaitre dans le papier."
    )

    latex = render_report_payload_to_latex(payload)

    assert r"\section*{Introduction}" in latex
    assert r"\section*{Materials and Methods}" in latex
    assert r"\section*{Results}" in latex
    assert r"\section*{Discussion}" in latex
    assert r"\section*{Conclusion}" in latex
    assert r"\section*{Reproducibility}" not in latex
    assert r"\section*{Artifacts}" not in latex
    assert r"\section*{6. Artefacts et fichiers générés}" not in latex
    assert "Ce bloc ne doit pas apparaitre" not in latex


def test_export_publication_report_bundle_copies_figure_files(monkeypatch, tmp_path):
    original_prefix = _reset_storage(monkeypatch, tmp_path)
    try:
        result = QSARReportingToolkit().export_publication_report_bundle(
            payload=_payload_with_figures(tmp_path),
            report_id="merck_hic_report",
            agent=DummyAgent(),
        )
    finally:
        S3.prefix = original_prefix

    figures = result["session_files"]["figures"]
    assert set(figures) == {"figures/01_parity_random.png", "figures/02_parity_scaffold.png"}
    assert Path(figures["figures/01_parity_random.png"]).read_bytes() == b"plot-a"
    assert Path(figures["figures/02_parity_scaffold.png"]).read_bytes() == b"plot-b"

    latex = Path(result["session_files"]["latex"]).read_text()
    assert r"\includegraphics" in latex
    assert r"\detokenize{figures/01_parity_random.png}" in latex
    assert r"\detokenize{figures/02_parity_scaffold.png}" in latex

    payload = json.loads(Path(result["session_files"]["payload"]).read_text())
    figure_block = payload["sections"][2]["blocks"][-1]
    assert figure_block["items"][0]["path"] == "figures/01_parity_random.png"

    with zipfile.ZipFile(result["session_files"]["zip"]) as archive:
        assert "figures/01_parity_random.png" in archive.namelist()
        assert "figures/02_parity_scaffold.png" in archive.namelist()

    original_prefix = _reset_storage(monkeypatch, tmp_path)
    try:
        second = QSARReportingToolkit().export_publication_report_bundle(
            payload=payload,
            report_id="merck_hic_report",
            agent=DummyAgent(),
        )
    finally:
        S3.prefix = original_prefix
    assert (
        Path(second["session_files"]["figures"]["figures/01_parity_random.png"]).read_bytes()
        == b"plot-a"
    )


def test_publication_export_auto_adds_persisted_parity_plots(monkeypatch, tmp_path):
    original_prefix = _reset_storage(monkeypatch, tmp_path)
    random_plot = tmp_path / "model" / "artifacts" / "plots" / "parity_plot_random_seed_1.png"
    random_plot_rmse = (
        tmp_path / "model" / "artifacts" / "plots" / "parity_plot_random_seed_1_rmse.png"
    )
    scaffold_plot = tmp_path / "model" / "artifacts" / "plots" / "parity_plot_scaffold.png"
    scaffold_plot_rmse = (
        tmp_path / "model" / "artifacts" / "plots" / "parity_plot_scaffold_rmse.png"
    )
    residual_plot = tmp_path / "model" / "artifacts" / "plots" / "residuals_plot_scaffold.png"
    random_plot.parent.mkdir(parents=True)
    random_plot.write_bytes(b"random-plot")
    random_plot_rmse.write_bytes(b"random-rmse-plot")
    scaffold_plot.write_bytes(b"scaffold-plot")
    scaffold_plot_rmse.write_bytes(b"scaffold-rmse-plot")
    residual_plot.write_bytes(b"residual-plot")
    metadata_path = tmp_path / "model" / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model_id": "pxr_model",
                "plot_artifacts": {
                    "parity_plot_random_seed_1": "artifacts/plots/parity_plot_random_seed_1.png",
                    "parity_plot_random_seed_1_rmse": "artifacts/plots/parity_plot_random_seed_1_rmse.png",
                    "parity_plot_scaffold": "artifacts/plots/parity_plot_scaffold.png",
                    "parity_plot_scaffold_rmse": "artifacts/plots/parity_plot_scaffold_rmse.png",
                    "residuals_plot_scaffold": "artifacts/plots/residuals_plot_scaffold.png",
                },
            }
        )
    )
    payload = init_report_payload(
        report_type="qsaria_publication",
        title="PXR QSAR Publication Report",
        intro="Payload intro.",
        metadata={},
    )
    add_section(payload, title="Results")
    markdown = "# PXR QSAR Publication Report\n\n## Results\n\nMetrics from training artifacts.\n"

    try:
        result = QSARReportingToolkit().export_publication_report_bundle(
            payload=payload,
            report_markdown=markdown,
            report_id="pxr_report",
            model_id="pxr_model",
            model_root=str(metadata_path.parent),
            metadata_path=str(metadata_path),
            agent=DummyAgent(),
        )
    finally:
        S3.prefix = original_prefix

    figures = result["session_files"]["figures"]
    assert set(figures) == {
        "figures/01_parity_plot_random_seed_1_rmse.png",
        "figures/02_parity_plot_scaffold_rmse.png",
    }
    assert (
        Path(figures["figures/01_parity_plot_random_seed_1_rmse.png"]).read_bytes()
        == b"random-rmse-plot"
    )
    assert (
        Path(figures["figures/02_parity_plot_scaffold_rmse.png"]).read_bytes()
        == b"scaffold-rmse-plot"
    )
    markdown_out = Path(result["session_files"]["markdown"]).read_text()
    assert "![Random split](figures/01_parity_plot_random_seed_1_rmse.png)" in markdown_out
    assert "![Scaffold split](figures/02_parity_plot_scaffold_rmse.png)" in markdown_out
    assert "residuals_plot" not in markdown_out
    latex = Path(result["session_files"]["latex"]).read_text()
    assert r"\detokenize{figures/01_parity_plot_random_seed_1_rmse.png}" in latex
    assert r"\detokenize{figures/02_parity_plot_scaffold_rmse.png}" in latex
    assert "residuals_plot" not in latex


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
    assert set(result["session_files"]) == {
        "markdown",
        "latex",
        "notebook",
        "payload",
        "manifest",
        "zip",
    }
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


def test_late_attach_publication_report_to_model_copies_figures(monkeypatch, tmp_path):
    original_prefix = _reset_storage(monkeypatch, tmp_path)
    try:
        agent = DummyAgent()
        QSARReportingToolkit().export_publication_report_bundle(
            payload=_payload_with_figures(tmp_path),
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
    assert (report_dir / "figures" / "01_parity_random.png").read_bytes() == b"plot-a"
    metadata = json.loads(metadata_path.read_text())
    assert (
        metadata["reports"]["latest_publication_report"]["files"]["figures"][
            "figures/01_parity_random.png"
        ]
        == "artifacts/reports/merck_hic_report/figures/01_parity_random.png"
    )


def test_qsar_report_prompt_requires_publication_export_and_no_invented_citations():
    instructions = "\n".join(QSAR_REPORT_INSTRUCTIONS)

    assert (
        "`Introduction`, `Materials and Methods`, `Results`, `Discussion`, `Conclusion`"
        in instructions
    )
    assert "at most five pages" in instructions
    assert (
        "Do not create standalone `Reproducibility`, `Artifacts`, `Generated files`, or `Files` sections"
        in instructions
    )
    assert (
        "Do not create standalone `Domaines d'applicabilite`, `Applicability domain`, `Evaluation de gouvernance`, or `Governance` subsections or paragraphs"
        in instructions
    )
    assert (
        "omit Activity Cliffs/SALI, applicability-domain/AD, and governance/status discussion entirely"
        in instructions
    )
    assert (
        "Do not add a `Fichiers exportes`, `Fichiers generes`, `Artifacts`, or file-inventory section inside the scientific report body"
        in instructions
    )
    assert "outside the report body" in instructions
    assert "PUBLICATION_CONTEXT_PACKET" in instructions
    assert "call `fetch_publication_context_url` first" in instructions
    assert "numbered inline citations such as `[1]` and `[2]`" in instructions
    assert "final `References` section after `Conclusion`" in instructions
    assert "Only list sources that are actually cited" in instructions
    assert "Do not introduce untrained backends, speculative future-work roadmaps" in instructions
    assert (
        "Never call prediction-history tools, dataframe probes, `build_prediction_report_payload`"
        in instructions
    )
    assert "do not fabricate literature background" in instructions
    assert "call `export_publication_report_bundle` before the final answer" in instructions
    assert (
        "do not call `build_prediction_report_payload`, `export_qsar_latex_report`" in instructions
    )
    assert "`report.payload.json` and `artifact_manifest.json`" in instructions
    assert "data/model_assets/internal/<model_id>/artifacts/reports/<report_id>/" in instructions


def test_qsar_reporting_toolkit_registers_url_context_fetcher():
    toolkit = QSARReportingToolkit()

    assert callable(toolkit.fetch_publication_context_url)
