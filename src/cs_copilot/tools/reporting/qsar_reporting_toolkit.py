#!/usr/bin/env python
# coding: utf-8
"""
Toolkit for canonical QSAR report payload and LaTeX export.
"""

from __future__ import annotations

import copy
import json
import re
import zipfile
from datetime import datetime
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd
from agno.agent import Agent
from agno.tools.toolkit import Toolkit

from cs_copilot.agents.qsar_report_payload import (
    add_bullets_block,
    add_files_block,
    add_kv_block,
    add_paragraph_block,
    add_section,
    add_table_block,
    init_report_payload,
)
from cs_copilot.storage import S3, OutputOperation, operation_rel_path
from cs_copilot.storage.layout import sanitize_path_part
from cs_copilot.tools.prediction.catalog import PredictionModelCatalog

from .qsar_latex import render_report_payload_to_latex, write_latex_report, write_payload_json


def _get_report_state(agent: Agent) -> Dict[str, Any]:
    state = agent.session_state.setdefault("qsar_report", {})
    state.setdefault("last_request", {})
    state.setdefault("last_result", {})
    return state


def _first_non_empty(*values: Any) -> Any:
    for value in values:
        if value not in (None, "", [], {}, ()):
            return value
    return None


def _format_metric_value(value: Any) -> Optional[str]:
    try:
        return f"{float(value):.3f}"
    except Exception:
        return None


def _format_metric_triplet(metrics: Dict[str, Any]) -> Optional[str]:
    r2 = _format_metric_value(metrics.get("r2") or metrics.get("r2_mean"))
    rmse = _format_metric_value(metrics.get("rmse") or metrics.get("rmse_mean"))
    mae = _format_metric_value(metrics.get("mae") or metrics.get("mae_mean"))
    parts: List[str] = []
    if r2 is not None:
        parts.append(f"R² = {r2}")
    if rmse is not None:
        parts.append(f"RMSE = {rmse}")
    if mae is not None:
        parts.append(f"MAE = {mae}")
    return ", ".join(parts) if parts else None


class _ReadableHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title = ""
        self._in_title = False
        self._skip_depth = 0
        self.parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in {"p", "br", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in {"p", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if not text or self._skip_depth:
            return
        if self._in_title:
            self.title = f"{self.title} {text}".strip()
        else:
            self.parts.append(text)

    def readable_text(self, *, max_chars: int) -> str:
        text = " ".join(" ".join(self.parts).split())
        return text[:max_chars].strip()


def _utc_stamp() -> str:
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def _safe_report_id(value: Optional[str]) -> str:
    return sanitize_path_part(value or f"qsaria_publication_{_utc_stamp()}")


def _payload_to_markdown(payload: Dict[str, Any]) -> str:
    lines = [f"# {payload.get('title', 'QSARIA publication report')}", ""]
    intro = str(payload.get("intro") or "").strip()
    if intro:
        lines.extend([intro, ""])
    metadata = payload.get("metadata") or {}
    if metadata:
        lines.extend(["## Report Metadata", ""])
        for key, value in metadata.items():
            if value not in (None, "", [], {}, ()):
                lines.append(f"- **{key}**: {value}")
        lines.append("")
    for section in payload.get("sections", []) or []:
        title = section.get("title")
        if title:
            lines.extend([f"## {title}", ""])
        for block in section.get("blocks", []) or []:
            block_title = block.get("title")
            if block_title:
                lines.extend([f"### {block_title}", ""])
            block_type = block.get("type")
            if block_type == "paragraph":
                lines.extend([str(block.get("text", "")).strip(), ""])
            elif block_type == "bullets":
                lines.extend(f"- {item}" for item in block.get("items", []) or [])
                lines.append("")
            elif block_type == "kv_list":
                for key, value in block.get("items", []) or []:
                    lines.append(f"- **{key}**: {value}")
                lines.append("")
            elif block_type == "table":
                columns = [str(column) for column in block.get("columns", []) or []]
                rows = block.get("rows", []) or []
                if not columns and rows and isinstance(rows[0], (list, tuple)) and len(rows[0]) > 1:
                    columns = [str(cell) for cell in rows[0]]
                    rows = rows[1:]
                if columns:
                    lines.append("| " + " | ".join(columns) + " |")
                    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
                    for row in rows:
                        padded = [str(cell) for cell in row[: len(columns)]]
                        padded.extend([""] * (len(columns) - len(padded)))
                        lines.append("| " + " | ".join(padded) + " |")
                    lines.append("")
            elif block_type == "files":
                for item in block.get("items", []) or []:
                    label = item.get("label", "File")
                    path = item.get("path", "")
                    lines.append(f"- **{label}**: `{path}`")
                lines.append("")
            elif block_type in {"figure", "figures", "figure_grid"}:
                caption = block.get("caption") or block_title or "Figure"
                lines.extend([f"**{caption}**", ""])
                for figure in block.get("items") or block.get("figures") or []:
                    path = (
                        figure.get("path")
                        or figure.get("image_path")
                        or figure.get("artifact_path")
                        or ""
                    )
                    figure_caption = figure.get("caption") or figure.get("name") or "Figure"
                    if path:
                        lines.extend([f"![{figure_caption}]({path})", ""])
    return "\n".join(lines).strip() + "\n"


PUBLICATION_BODY_DROP_TERMS = (
    "activity cliffs",
    "activity-cliff",
    "sali",
    "structure-activity landscape index",
    "governance",
    "gouvernance",
    "workflow_demo",
    "robust_validated",
    "registered with",
    "model registration",
    "model catalog",
    "catalog status",
    "applicability domain",
    "applicability-domain",
    "domain of applicability",
    "domaine d'applic",
    "hybrid_morgan_domain",
    "out-of-domain",
    "in-domain",
    "edge-domain",
    "edge-of-domain",
    "in-domain threshold",
    "edge_of_domain",
    "out_of_domain",
    "future work",
    "graph neural",
    "ensemble approaches",
    "alternative modeling approaches",
    "repeated holdout",
    "k-fold",
    "cross-validation would provide",
    "hyperparameter optimization",
)


def _publication_body_drop_text(value: Any) -> bool:
    text = str(value or "").lower()
    return any(term in text for term in PUBLICATION_BODY_DROP_TERMS)


def _strip_publication_sentences(text: str) -> str:
    blocks = re.split(r"(\n\s*#{1,6}\s+.+)", str(text or "").strip())
    cleaned: List[str] = []
    for block in blocks:
        if not block:
            continue
        if re.match(r"\n\s*#{1,6}\s+", block):
            cleaned.append(block.strip())
            continue
        parts = re.split(r"(?<=[.!?])\s+", block.strip())
        kept = [part for part in parts if part and not _publication_body_drop_text(part)]
        if kept:
            cleaned.append(" ".join(kept).strip())
    return "\n\n".join(cleaned).strip()


def _sanitize_publication_markdown(markdown: str) -> str:
    blocks = re.split(r"\n{2,}", str(markdown or "").strip())
    kept: List[str] = []
    skip_level: Optional[int] = None
    for block in blocks:
        first = block.splitlines()[0].strip() if block.strip() else ""
        heading = re.match(r"^(#{1,6})\s+(.+)$", first)
        lead = re.match(r"^\*\*([^*]+)\*\*", first)
        if heading and skip_level is not None and len(heading.group(1)) <= skip_level:
            skip_level = None
        if skip_level is not None and lead:
            skip_level = None
        if skip_level is not None:
            continue
        if heading and _publication_body_drop_text(heading.group(2)):
            skip_level = len(heading.group(1))
            continue
        if lead and _publication_body_drop_text(lead.group(1)):
            continue
        if _publication_body_drop_text(block):
            block = _strip_publication_sentences(block)
        if block.strip():
            kept.append(block.strip())
    return "\n\n".join(kept) + ("\n" if kept else "")


def _sanitize_publication_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload = copy.deepcopy(payload)
    payload["intro"] = _strip_publication_sentences(str(payload.get("intro") or ""))
    sections = []
    for section in payload.get("sections", []) or []:
        if _publication_body_drop_text(section.get("title")):
            continue
        clean_blocks = []
        for block in section.get("blocks", []) or []:
            block_type = str(block.get("type") or "").lower()
            if _publication_body_drop_text(block.get("title")) or _publication_body_drop_text(
                block.get("caption")
            ):
                continue
            if block_type == "paragraph":
                text = str(block.get("text") or "")
                lead = re.match(r"^\*\*([^*]+)\*\*", text.strip())
                if lead and _publication_body_drop_text(lead.group(1)):
                    continue
                text = (
                    _strip_publication_sentences(text)
                    if _publication_body_drop_text(text)
                    else text
                )
                if not text.strip():
                    continue
                block = {**block, "text": text}
            elif block_type == "subheading" and _publication_body_drop_text(block.get("text")):
                continue
            clean_blocks.append(block)
        if clean_blocks or not section.get("blocks"):
            sections.append({**section, "blocks": clean_blocks})
    payload["sections"] = sections
    return payload


def _repair_publication_table_block(block: Dict[str, Any]) -> Dict[str, Any]:
    if str(block.get("type") or "").lower() != "table":
        return block
    rows = block.get("rows") or []
    if (
        block.get("columns")
        or not rows
        or not isinstance(rows[0], (list, tuple))
        or len(rows[0]) <= 1
    ):
        return block
    return {**block, "columns": [str(cell) for cell in rows[0]], "rows": rows[1:]}


def _prepare_publication_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload = _sanitize_publication_payload(payload)
    metadata = payload.setdefault("metadata", {})
    metadata.setdefault("generated_date", _utc_stamp())
    for section in payload.get("sections", []) or []:
        section["blocks"] = [
            _repair_publication_table_block(block) for block in section.get("blocks", []) or []
        ]
    return payload


def _block_text(block: Dict[str, Any]) -> str:
    for key in ("text", "content", "markdown", "body"):
        value = block.get(key)
        if value not in (None, "", [], {}, ()):
            if isinstance(value, list):
                return "\n".join(str(item) for item in value)
            return str(value)
    return ""


def _is_markdown_table_separator(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(set(cell) <= {"-", ":"} and "-" in cell for cell in cells)


def _is_markdown_table_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|")


def _split_markdown_table_row(line: str) -> List[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _plain_markdown_caption(line: str) -> str:
    text = str(line or "").strip()
    text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text)
    text = re.sub(r"^\*\*([^*]+)\*\*\s*", r"\1 ", text).strip()
    text = re.sub(r"^\*([^*]+)\*\s*$", r"\1", text).strip()
    return text


def _looks_like_table_caption(line: str) -> bool:
    return bool(
        re.match(r"^(?:table|tableau)\s+\d+[.:]\s+", _plain_markdown_caption(line), re.I)
    )


def _flush_markdown_paragraph(section: Dict[str, Any], paragraph: List[str]) -> None:
    text = "\n".join(paragraph).strip()
    if text:
        add_paragraph_block(section, title="", text=text)
    paragraph.clear()


def _add_markdown_report_blocks(section: Dict[str, Any], lines: List[str]) -> None:
    paragraph: List[str] = []
    cursor = 0
    while cursor < len(lines):
        line = lines[cursor]
        if (
            cursor + 1 < len(lines)
            and _is_markdown_table_row(line)
            and _is_markdown_table_separator(lines[cursor + 1])
        ):
            caption = ""
            if paragraph:
                last_non_empty = next(
                    (i for i in range(len(paragraph) - 1, -1, -1) if paragraph[i].strip()),
                    None,
                )
                if last_non_empty is not None and _looks_like_table_caption(
                    paragraph[last_non_empty]
                ):
                    caption = _plain_markdown_caption(paragraph[last_non_empty])
                    del paragraph[last_non_empty:]
            _flush_markdown_paragraph(section, paragraph)

            columns = _split_markdown_table_row(line)
            rows: List[List[str]] = []
            cursor += 2
            while cursor < len(lines) and _is_markdown_table_row(lines[cursor]):
                rows.append(_split_markdown_table_row(lines[cursor]))
                cursor += 1

            while cursor < len(lines) and not lines[cursor].strip():
                cursor += 1
            if not caption and cursor < len(lines) and _looks_like_table_caption(lines[cursor]):
                caption = _plain_markdown_caption(lines[cursor])
                cursor += 1

            block = {
                "type": "table",
                "title": "",
                "columns": columns,
                "rows": rows,
            }
            if caption:
                block["caption"] = caption
                block["label"] = f"tab:{caption}"
            section.setdefault("blocks", []).append(block)
            continue

        paragraph.append(line)
        cursor += 1

    _flush_markdown_paragraph(section, paragraph)


def _markdown_to_payload(
    markdown: str, *, report_id: str, title: Optional[str] = None
) -> Dict[str, Any]:
    first_heading = None
    for line in markdown.splitlines():
        if line.startswith("#"):
            first_heading = line.lstrip("#").strip()
            break
    payload = init_report_payload(
        report_type="qsaria_publication",
        title=title or first_heading or "QSARIA publication report",
        intro="",
        metadata={"report_id": report_id, "generated_date": _utc_stamp()},
    )
    current_title = "Publication Report"
    current_lines: List[str] = []

    def flush_section() -> None:
        text = "\n".join(current_lines).strip()
        if not text:
            return
        section = add_section(payload, title=current_title)
        _add_markdown_report_blocks(section, current_lines)

    for line in markdown.splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            flush_section()
            current_title = line.lstrip("#").strip()
            current_lines = []
            continue
        current_lines.append(line)
    flush_section()
    if not payload["sections"]:
        section = add_section(payload, title="Publication Report")
        add_paragraph_block(section, title="", text=markdown)
    payload["source_markdown"] = markdown
    return payload


def _heading_key(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s*", "", text)
    return text


def _merge_figure_blocks(source: Dict[str, Any], target: Dict[str, Any]) -> None:
    target_by_title = {
        _heading_key(section.get("title")): section for section in target.get("sections", []) or []
    }
    fallback = target_by_title.get("results")
    if fallback is None:
        fallback = add_section(target, title="Results")
        target_by_title["results"] = fallback

    for source_section in source.get("sections", []) or []:
        target_section = target_by_title.get(_heading_key(source_section.get("title"))) or fallback
        for block in source_section.get("blocks", []) or []:
            if str(block.get("type") or "").lower() in {"figure", "figures", "figure_grid"}:
                target_section.setdefault("blocks", []).append(copy.deepcopy(block))


def _plot_artifacts_from_metadata_path(
    metadata_path: Optional[str], model_root: Optional[str]
) -> Dict[str, str]:
    candidates = [Path(metadata_path).expanduser()] if metadata_path else []
    if model_root:
        candidates.append(Path(model_root).expanduser() / "metadata.json")
    for candidate in candidates:
        if not candidate.exists():
            continue
        metadata = json.loads(candidate.read_text(encoding="utf-8"))
        plots = (
            metadata.get("plot_artifacts")
            or metadata.get("artifacts", {}).get("plot_artifacts")
            or {}
        )
        if plots:
            return {str(key): str(value) for key, value in plots.items()}
    return {}


def _resolve_plot_source(path: Any, model_root: Optional[str]) -> str:
    raw = str(path or "").strip()
    if not raw:
        return ""
    source = Path(raw).expanduser()
    if source.exists():
        return str(source)
    if model_root and not source.is_absolute():
        candidate = Path(model_root).expanduser() / raw
        if candidate.exists():
            return str(candidate)
    return raw


def _plot_source_is_usable(path: Any, model_root: Optional[str]) -> bool:
    resolved = _resolve_plot_source(path, model_root)
    if not resolved:
        return False
    if resolved.startswith("figures/") or "://" in resolved:
        return True
    return Path(resolved).expanduser().exists()


def _figure_split_role(*values: Any) -> Optional[str]:
    text = " ".join(str(value or "").lower() for value in values)
    if "scaffold" in text:
        return "scaffold"
    if "random" in text or "aleatoire" in text or "aléatoire" in text:
        return "random"
    return None


def _publication_figure_candidates(payload: Dict[str, Any]) -> Dict[str, List[tuple[bool, str]]]:
    candidates: Dict[str, List[tuple[bool, str]]] = {"random": [], "scaffold": []}
    for section in payload.get("sections", []) or []:
        for block in section.get("blocks", []) or []:
            if str(block.get("type") or "").lower() not in {"figure", "figures", "figure_grid"}:
                continue
            for figure in block.get("items") or block.get("figures") or []:
                path = figure.get("path") or figure.get("image_path") or figure.get("artifact_path")
                role = _figure_split_role(path, figure.get("caption"), figure.get("name"))
                if role and path:
                    candidates[role].append(("_rmse" in str(path).lower(), str(path)))
    return candidates


def _strip_publication_figure_blocks(payload: Dict[str, Any]) -> None:
    for section in payload.get("sections", []) or []:
        section["blocks"] = [
            block
            for block in section.get("blocks", []) or []
            if str(block.get("type") or "").lower() not in {"figure", "figures", "figure_grid"}
        ]


def _choose_publication_plot(candidates: List[tuple[bool, str]], model_root: Optional[str]) -> str:
    for _preferred, path in sorted(candidates, key=lambda item: item[0], reverse=True):
        if _plot_source_is_usable(path, model_root):
            return _resolve_plot_source(path, model_root)
    return ""


def _auto_add_publication_parity_figures(
    payload: Dict[str, Any],
    *,
    model_root: Optional[str] = None,
    metadata_path: Optional[str] = None,
) -> Dict[str, Any]:
    candidates = _publication_figure_candidates(payload)
    _strip_publication_figure_blocks(payload)
    metadata = payload.get("metadata") or {}
    plot_artifacts = {
        **_plot_artifacts_from_metadata_path(metadata_path, model_root),
        **{str(key): str(value) for key, value in (metadata.get("plot_artifacts") or {}).items()},
    }
    for name, path in sorted(plot_artifacts.items()):
        role = _figure_split_role(name, path)
        if role and str(name).startswith("parity_plot_"):
            candidates[role].append((str(name).endswith("_rmse"), path))

    random_plot = _choose_publication_plot(candidates["random"], model_root)
    scaffold_plot = _choose_publication_plot(candidates["scaffold"], model_root)
    figures = [
        {"path": random_plot, "caption": "Random split"},
        {"path": scaffold_plot, "caption": "Scaffold split"},
    ]
    figures = [figure for figure in figures if figure["path"]]
    if not figures:
        return payload

    results = next(
        (
            section
            for section in payload.get("sections", []) or []
            if _heading_key(section.get("title")) == "results"
        ),
        None,
    )
    if results is None:
        results = add_section(payload, title="Results")
    results.setdefault("blocks", []).append(
        {
            "type": "figure_grid",
            "title": "Parity plots",
            "caption": "Parity plots for the selected QSAR model.",
            "label": "fig:parity-plots",
            "items": figures,
        }
    )
    return payload


def _notebook_json(markdown: str, *, title: str) -> str:
    return (
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "markdown",
                        "metadata": {},
                        "source": [f"# {title}\n\n", *markdown.splitlines(keepends=True)],
                    }
                ],
                "metadata": {
                    "kernelspec": {
                        "display_name": "Python 3",
                        "language": "python",
                        "name": "python3",
                    },
                    "language_info": {"name": "python"},
                },
                "nbformat": 4,
                "nbformat_minor": 5,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


def _write_session_file(rel_path: str, data: str | bytes, mode: str) -> str:
    with S3.open(rel_path, mode) as handle:
        handle.write(data)
    return S3.path(rel_path)


def _write_local_file(path: Path, data: str | bytes, mode: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if "b" in mode:
        path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    else:
        path.write_text(data if isinstance(data, str) else data.decode("utf-8"), encoding="utf-8")
    return str(path)


def _zip_bytes(files: Dict[str, str | bytes]) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename, data in files.items():
            archive.writestr(filename, data)
    return buffer.getvalue()


def _publication_figure_files(
    payload: Dict[str, Any],
    *,
    report_dir: Optional[Path] = None,
) -> tuple[Dict[str, Any], Dict[str, bytes]]:
    payload = copy.deepcopy(payload)
    files: Dict[str, bytes] = {}
    counter = 1
    for section in payload.get("sections", []) or []:
        for block in section.get("blocks", []) or []:
            if block.get("type") not in {"figure", "figures", "figure_grid"}:
                continue
            for figure in block.get("items") or block.get("figures") or []:
                source = (
                    figure.get("path") or figure.get("image_path") or figure.get("artifact_path")
                )
                if not source:
                    continue
                if str(source).startswith("figures/"):
                    candidate = report_dir / str(source) if report_dir else None
                    if candidate and candidate.exists():
                        files[str(source)] = candidate.read_bytes()
                    figure["path"] = str(source)
                    figure["image_path"] = str(source)
                    continue
                suffix = Path(str(source)).suffix or ".png"
                filename = (
                    f"figures/{counter:02d}_{sanitize_path_part(Path(str(source)).stem)}{suffix}"
                )
                files[filename] = _read_file_ref(str(source))
                figure["path"] = filename
                figure["image_path"] = filename
                counter += 1
    return payload, files


def _read_file_ref(path: str) -> bytes:
    local_path = Path(path)
    if local_path.exists():
        return local_path.read_bytes()
    with S3.open(path, "rb") as handle:
        return handle.read()


def _relative_to_model_root(path: Path, model_root: Path) -> str:
    return path.relative_to(model_root).as_posix()


def _update_model_metadata(
    *,
    metadata_path: Path,
    model_root: Path,
    report_id: str,
    files: Dict[str, Any],
) -> None:
    payload: Dict[str, Any] = {}
    if metadata_path.exists():
        try:
            payload = json.loads(metadata_path.read_text())
        except Exception:
            payload = {}
    entry = {
        "report_id": report_id,
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "files": files,
    }
    reports = payload.setdefault("reports", {})
    existing = [
        item
        for item in reports.get("publication_reports", [])
        if item.get("report_id") != report_id
    ]
    reports["publication_reports"] = [*existing, entry]
    reports["latest_publication_report"] = entry
    payload.setdefault("artifacts", {})["publication_reports"] = files
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def attach_publication_bundle_to_model(
    *,
    bundle: Dict[str, Any],
    model_id: str,
    model_root: str,
    metadata_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Copy a publication report bundle into a persisted model artifact folder."""
    root = Path(model_root).expanduser().resolve()
    report_id = _safe_report_id(bundle.get("report_id") or model_id)
    reports_dir = root / "artifacts" / "reports" / report_id
    session_files = bundle.get("session_files") or {}
    model_files: Dict[str, Any] = {}
    for kind, source in session_files.items():
        if not source:
            continue
        suffix = Path(str(source)).suffix or ".txt"
        if isinstance(source, dict):
            model_files[kind] = {}
            for name, figure_source in source.items():
                target = reports_dir / "figures" / Path(str(name)).name
                _write_local_file(target, _read_file_ref(str(figure_source)), "wb")
                model_files[kind][name] = _relative_to_model_root(target, root)
        else:
            suffix = Path(str(source)).suffix or ".txt"
            filename = {
                "markdown": "report.md",
                "latex": "report.tex",
                "notebook": "report.ipynb",
                "payload": "report.payload.json",
                "manifest": "artifact_manifest.json",
                "zip": "publication_report_bundle.zip",
            }.get(kind, f"{sanitize_path_part(kind)}{suffix}")
            target = reports_dir / filename
            _write_local_file(target, _read_file_ref(str(source)), "wb")
            model_files[kind] = _relative_to_model_root(target, root)

    if model_files:
        resolved_metadata_path = (
            Path(metadata_path).expanduser().resolve() if metadata_path else root / "metadata.json"
        )
        _update_model_metadata(
            metadata_path=resolved_metadata_path,
            model_root=root,
            report_id=report_id,
            files=model_files,
        )
    return {
        "attached": bool(model_files),
        "model_id": model_id,
        "model_root": str(root),
        "report_id": report_id,
        "model_files": model_files,
    }


def attach_latest_publication_report_to_model(
    *,
    agent: Optional[Agent],
    model_id: str,
    model_root: Optional[str],
    metadata_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if agent is None or not model_root:
        return None
    state = _get_report_state(agent)
    bundle = state.get("last_result", {}).get("publication_bundle")
    if not bundle:
        return None
    result = attach_publication_bundle_to_model(
        bundle=bundle,
        model_id=model_id,
        model_root=model_root,
        metadata_path=metadata_path,
    )
    state["last_result"]["publication_bundle"] = {**bundle, "model_attachment": result}
    return result


def _extract_validation_summary(
    record: Any,
    metadata_payload: Optional[Dict[str, Any]],
) -> Dict[str, Optional[str]]:
    metric_source = {}
    if metadata_payload:
        metric_source = dict(metadata_payload.get("known_metrics") or {})
    if not metric_source and record is not None:
        metric_source = dict(getattr(record, "known_metrics", {}) or {})

    protocol_name = _first_non_empty(
        metadata_payload.get("validation_protocol") if metadata_payload else None,
        (
            (metadata_payload.get("training_data") or {}).get("validation_protocol")
            if metadata_payload
            else None
        ),
        (
            getattr(record, "training_data_summary", {}).get("validation_protocol")
            if record is not None
            else None
        ),
    )

    scaffold_metrics = (
        metric_source.get("scaffold")
        or metric_source.get("scaffold_test")
        or metric_source.get("scaffold_split")
        or {}
    )
    random_metrics = (
        metric_source.get("random")
        or metric_source.get("random_test")
        or metric_source.get("random_split")
        or {}
    )
    cluster_metrics = (
        metric_source.get("cluster")
        or metric_source.get("cluster_test")
        or metric_source.get("cluster_kmeans_split")
        or {}
    )
    test_metrics = metric_source.get("test") or {}

    reference_label = None
    reference_metrics: Dict[str, Any] = {}
    if scaffold_metrics:
        reference_label = "scaffold"
        reference_metrics = scaffold_metrics
    elif cluster_metrics:
        reference_label = "cluster"
        reference_metrics = cluster_metrics
    elif random_metrics:
        reference_label = "random"
        reference_metrics = random_metrics
    elif test_metrics:
        reference_label = "test"
        reference_metrics = test_metrics

    random_summary = None
    if random_metrics:
        random_triplet = _format_metric_triplet(random_metrics)
        random_r2_std = _format_metric_value(random_metrics.get("r2_std"))
        random_rmse_std = _format_metric_value(random_metrics.get("rmse_std"))
        if random_triplet and random_r2_std is not None and random_rmse_std is not None:
            random_summary = (
                f"{random_triplet}, R² std = {random_r2_std}, RMSE std = {random_rmse_std}"
            )
        else:
            random_summary = random_triplet

    return {
        "protocol": str(protocol_name) if protocol_name else None,
        "reference_split": reference_label,
        "reference_metrics": (
            _format_metric_triplet(reference_metrics) if reference_metrics else None
        ),
        "random_metrics": random_summary,
    }


class QSARReportingToolkit(Toolkit):
    def __init__(self):
        super().__init__("qsar_reporting")
        self.register(self.init_qsar_report_payload)
        self.register(self.append_qsar_report_section)
        self.register(self.build_prediction_report_payload)
        self.register(self.export_qsar_latex_report)
        self.register(self.export_latest_prediction_report_bundle)
        self.register(self.export_publication_report_bundle)
        self.register(self.fetch_publication_context_url)

    def init_qsar_report_payload(
        self,
        *,
        report_type: str,
        title: str,
        intro: str,
        metadata: Optional[Dict[str, Any]] = None,
        agent: Optional[Agent] = None,
    ) -> Dict[str, Any]:
        payload = init_report_payload(
            report_type=report_type,
            title=title,
            intro=intro,
            metadata=metadata or {},
        )
        if agent is not None:
            state = _get_report_state(agent)
            state["last_request"] = {
                "report_type": report_type,
                "title": title,
            }
            state["last_result"]["report_payload"] = payload
        return payload

    def append_qsar_report_section(
        self,
        *,
        payload: Dict[str, Any],
        section_title: str,
        blocks: List[Dict[str, Any]],
        agent: Optional[Agent] = None,
    ) -> Dict[str, Any]:
        section = add_section(payload, title=section_title)
        for block in blocks:
            block_type = str(block.get("type") or "").lower()
            block_title = block.get("title") or block.get("heading") or ""
            if block_type == "table":
                table_block = {
                    "type": "table",
                    "title": block_title,
                    "columns": block.get("columns") or block.get("headers") or [],
                    "rows": block.get("rows", []),
                }
                for key in ("caption", "label", "column_widths", "widths"):
                    if key in block:
                        table_block[key] = block[key]
                section.setdefault("blocks", []).append(table_block)
            elif block_type in {"bullets", "list"}:
                add_bullets_block(
                    section, title=block.get("title", ""), items=block.get("items", [])
                )
            elif block_type == "kv_list":
                add_kv_block(section, title=block.get("title", ""), items=block.get("items", []))
            elif block_type == "files":
                add_files_block(section, title=block.get("title", ""), items=block.get("items", []))
            elif block_type in {"figure", "figures", "figure_grid"}:
                section.setdefault("blocks", []).append(dict(block))
            elif block_type == "subheading":
                section.setdefault("blocks", []).append(
                    {"type": "subheading", "text": block.get("text") or block_title}
                )
            else:
                text = _block_text(block)
                if text:
                    add_paragraph_block(section, title=block_title, text=text)
        if agent is not None:
            _get_report_state(agent)["last_result"]["report_payload"] = payload
        return payload

    def build_prediction_report_payload(
        self,
        *,
        max_preview_rows: int = 10,
        agent: Optional[Agent] = None,
    ) -> Dict[str, Any]:
        if agent is None:
            raise ValueError("Agent is required to build a prediction report payload")

        prediction_state = agent.session_state.get("prediction_models", {})
        history = prediction_state.get("prediction_history") or []
        if not history:
            raise ValueError("No prediction history is available to build a report payload")

        latest = history[-1]
        preds_path = latest.get("preds_path")
        model_id = latest.get("model_id")
        if not preds_path or not Path(preds_path).exists():
            raise ValueError("Latest prediction file is not available")

        catalog = PredictionModelCatalog.load()
        catalog.refresh_from_internal_store(persist=False)
        record = next((item for item in catalog.list_models() if item.model_id == model_id), None)

        df = pd.read_csv(preds_path)
        ad_columns = latest.get("applicability_domain_columns") or []
        ad_summary = latest.get("applicability_domain") or {}

        target_column = None
        if record and record.task.target_columns:
            candidate = record.task.target_columns[0]
            if candidate in df.columns:
                target_column = candidate
        if target_column is None:
            non_aux = [column for column in df.columns if column not in {"smiles", *ad_columns}]
            target_column = non_aux[0] if non_aux else None

        reliability_map = {
            "in_domain": "Elevee",
            "edge_of_domain": "Moderee",
            "out_of_domain": "Faible",
        }
        recommendation_map = {
            "in_domain": "Prediction fiable",
            "edge_of_domain": "Prediction a interpreter avec prudence",
            "out_of_domain": "Prediction indicative uniquement",
        }

        report_type = "prediction"
        title = "Rapport des predictions QSAR"
        intro = "Voici les resultats des predictions pour les molecules fournies."
        metadata = {
            "model_id": model_id or "",
            "display_name": getattr(record, "display_name", None) or model_id or "",
            "final_status": getattr(record, "status", None) or "",
            "generated_date": pd.Timestamp.now(tz="Europe/Paris").strftime("%d/%m/%Y"),
        }
        payload = init_report_payload(
            report_type=report_type,
            title=title,
            intro=intro,
            metadata=metadata,
        )

        model_section = add_section(payload, title="Modele utilise")
        model_items: List[List[str]] = [
            ["Identifiant", model_id or "non_disponible"],
            [
                "Nom d'affichage",
                getattr(record, "display_name", None) or (model_id or "non_disponible"),
            ],
            ["Statut de gouvernance", getattr(record, "status", None) or "non_disponible"],
            [
                "Backend",
                getattr(record, "backend_name", None)
                or latest.get("backend_name", "non_disponible"),
            ],
        ]
        if record and record.task.task_type:
            model_items.append(["Type de tache", record.task.task_type])
        if target_column:
            model_items.append(["Cible", target_column])
        metadata_payload: Dict[str, Any] = {}
        if record and record.metadata_path and Path(record.metadata_path).exists():
            try:
                import json

                metadata_payload = json.loads(Path(record.metadata_path).read_text())
                if metadata_payload.get("trained_date"):
                    model_items.append(["Date de l'entrainement", metadata_payload["trained_date"]])
                if metadata_payload.get("trained_time"):
                    model_items.append(
                        ["Heure de l'entrainement", metadata_payload["trained_time"]]
                    )
            except Exception:
                metadata_payload = {}

        validation_summary = _extract_validation_summary(record, metadata_payload)
        if validation_summary.get("protocol"):
            model_items.append(["Protocole de validation", validation_summary["protocol"]])
        if validation_summary.get("reference_split"):
            model_items.append(["Split de reference", validation_summary["reference_split"]])
        if validation_summary.get("reference_metrics"):
            model_items.append(["Metriques de reference", validation_summary["reference_metrics"]])
        if validation_summary.get("random_metrics"):
            model_items.append(["Metriques random", validation_summary["random_metrics"]])

        if ad_summary:
            method = ad_summary.get("method", "hybrid_morgan_domain")
            ref_size = ad_summary.get("train_size") or ad_summary.get("reference_size")
            model_items.append(
                [
                    "Domaine d'applicabilite",
                    f"{method} ({ref_size} molecules de reference)" if ref_size else method,
                ]
            )
        add_kv_block(model_section, title="Modele utilise", items=model_items)

        prediction_section = add_section(payload, title="Resultats des predictions")
        preview_df = df.copy()
        if "ad_status" in preview_df.columns:
            preview_df["Fiabilite"] = preview_df["ad_status"].map(reliability_map).fillna("")
        if "smiles" in preview_df.columns:
            preview_df = preview_df.rename(columns={"smiles": "SMILES"})
        if target_column and target_column in preview_df.columns:
            preview_df = preview_df.rename(columns={target_column: "Y predit"})
        if "ad_status" in preview_df.columns:
            preview_df = preview_df.rename(columns={"ad_status": "Statut AD"})
        preview_columns: List[str] = []
        if "SMILES" in preview_df.columns:
            preview_columns.append("SMILES")
        if "Y predit" in preview_df.columns:
            preview_columns.append("Y predit")
        if "Statut AD" in preview_df.columns:
            preview_columns.append("Statut AD")
        if "Fiabilite" in preview_df.columns:
            preview_columns.append("Fiabilite")
        if not preview_columns:
            preview_columns = list(preview_df.columns[: min(4, len(preview_df.columns))])
        preview_rows = (
            preview_df[preview_columns]
            .head(max_preview_rows)
            .fillna("")
            .astype(str)
            .values.tolist()
        )
        add_table_block(
            prediction_section,
            title="Resultats des predictions",
            columns=preview_columns,
            rows=preview_rows,
        )

        ad_section = add_section(payload, title="Evaluation de fiabilite par statut AD")
        ad_rows: List[List[str]] = []
        if "ad_status" in df.columns:
            counts = df["ad_status"].fillna("non_disponible").value_counts().to_dict()
            for status in ["in_domain", "edge_of_domain", "out_of_domain"]:
                count = counts.get(status, 0)
                percentage = (count / len(df) * 100.0) if len(df) else 0.0
                ad_rows.append(
                    [
                        status,
                        str(count),
                        f"{percentage:.0f}%",
                        reliability_map.get(status, ""),
                        recommendation_map.get(status, ""),
                    ]
                )
        else:
            ad_rows.append(
                [
                    "non_disponible",
                    str(len(df)),
                    "100%",
                    "Non disponible",
                    "Statut AD non disponible",
                ]
            )
        add_table_block(
            ad_section,
            title="Evaluation de fiabilite par statut AD",
            columns=["Statut AD", "Nombre", "Fraction", "Fiabilite", "Interpretation"],
            rows=ad_rows,
        )
        if ad_summary.get("thresholds"):
            thresholds = ad_summary["thresholds"]
            threshold_items: List[str] = []
            if thresholds.get("in_domain_min") is not None:
                threshold_items.append(f"Seuil in_domain : {thresholds['in_domain_min']}")
            if thresholds.get("edge_domain_min") is not None:
                threshold_items.append(f"Seuil edge_of_domain : {thresholds['edge_domain_min']}")
            if threshold_items:
                add_bullets_block(
                    ad_section,
                    title="Seuils de similarite",
                    items=threshold_items,
                )

        summary_section = add_section(payload, title="Resume statistique")
        summary_items = [f"Nombre de molecules : {len(df)}"]
        if target_column and target_column in df.columns:
            values = pd.to_numeric(df[target_column], errors="coerce").dropna()
            if not values.empty:
                summary_items.extend(
                    [
                        f"Valeur minimale : {values.min():.3f}",
                        f"Valeur maximale : {values.max():.3f}",
                        f"Moyenne : {values.mean():.3f}",
                        f"Ecart-type : {values.std(ddof=0):.3f}",
                    ]
                )
        if "ad_status" in df.columns:
            counts = df["ad_status"].value_counts(dropna=False).to_dict()
            for status in ["in_domain", "edge_of_domain", "out_of_domain"]:
                if status in counts:
                    summary_items.append(f"{status} : {counts[status]}")
        add_bullets_block(summary_section, title="Resume statistique", items=summary_items)

        interpretation_section = add_section(payload, title="Interpretation des valeurs Y")
        interpretation_items = [
            "Echelle : unitless_log_scale",
            "Valeurs positives : lipophilicite plus elevee.",
            "Valeurs negatives : lipophilicite plus faible.",
        ]
        if target_column:
            interpretation_items.append(f"Colonne de prediction : {target_column}")
        add_bullets_block(
            interpretation_section,
            title="Interpretation des valeurs Y",
            items=interpretation_items,
        )

        files_section = add_section(payload, title="Fichier de resultats complet")
        file_items = [
            {
                "label": "CSV des predictions",
                "path": str(Path(preds_path).resolve()),
                "kind": "prediction_csv",
            }
        ]
        add_files_block(files_section, title="Fichier de resultats complet", items=file_items)

        recommendations_section = add_section(payload, title="Recommandations d'utilisation")
        recommendations = [
            "Utilisable pour la priorisation de molecules `in_domain`.",
            "A interpreter avec prudence pour les molecules `edge_of_domain`.",
            "Non recommande pour les molecules `out_of_domain` sans validation supplementaire.",
        ]
        add_bullets_block(
            recommendations_section,
            title="Recommandations d'utilisation",
            items=recommendations,
        )

        state = _get_report_state(agent)
        state["last_request"] = {"report_type": report_type, "title": title}
        state["last_result"]["report_payload"] = payload
        return payload

    def export_qsar_latex_report(
        self,
        *,
        payload: Dict[str, Any],
        output_dir: Optional[str] = None,
        basename: Optional[str] = None,
        agent: Optional[Agent] = None,
    ) -> Dict[str, Any]:
        if str(payload.get("report_type") or "").lower() in {"publication", "qsaria_publication"}:
            return self.export_publication_report_bundle(
                payload=payload,
                report_id=basename,
                agent=agent,
            )
        root = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else Path(
                S3.path(operation_rel_path(OutputOperation.REPORTS, "qsaria_publication"))
            ).resolve()
        )
        root.mkdir(parents=True, exist_ok=True)
        name = basename or f"{payload.get('report_type', 'qsar_report')}_report"
        tex_path = root / f"{name}.tex"
        json_path = root / f"{name}.payload.json"
        latex_result = write_latex_report(payload, str(tex_path))
        payload_result = write_payload_json(payload, str(json_path))
        result = {
            **latex_result,
            **payload_result,
        }
        if agent is not None:
            state = _get_report_state(agent)
            state["last_result"]["report_payload"] = payload
            state["last_result"]["latex_report_path"] = result["report_path"]
            state["last_result"]["report_payload_path"] = result["payload_path"]
        return result

    def export_latest_prediction_report_bundle(
        self,
        *,
        output_dir: Optional[str] = None,
        basename: Optional[str] = None,
        max_preview_rows: int = 10,
        agent: Optional[Agent] = None,
    ) -> Dict[str, Any]:
        if agent is None:
            raise ValueError("Agent is required to export the latest prediction report bundle")

        payload = self.build_prediction_report_payload(
            max_preview_rows=max_preview_rows,
            agent=agent,
        )
        model_id = payload.get("metadata", {}).get("model_id") or "prediction"
        safe_name = str(model_id).replace("/", "_").replace(" ", "_")
        name = basename or f"{safe_name}_prediction_report"
        result = self.export_qsar_latex_report(
            payload=payload,
            output_dir=output_dir,
            basename=name,
            agent=agent,
        )
        result["report_payload"] = payload
        return result

    def export_publication_report_bundle(
        self,
        *,
        payload: Optional[Dict[str, Any]] = None,
        report_markdown: Optional[str] = None,
        report_id: Optional[str] = None,
        basename: Optional[str] = None,
        model_id: Optional[str] = None,
        model_root: Optional[str] = None,
        metadata_path: Optional[str] = None,
        agent: Optional[Agent] = None,
    ) -> Dict[str, Any]:
        """Export a QSARIA publication report as Markdown, LaTeX, notebook, payload, manifest, and zip."""
        resolved_report_id = _safe_report_id(report_id or basename)
        if report_markdown:
            report_markdown = _sanitize_publication_markdown(report_markdown)
        if payload is not None:
            payload = _prepare_publication_payload(payload)
        if payload is None:
            if not report_markdown:
                raise ValueError("payload or report_markdown is required")
            payload = _prepare_publication_payload(
                _markdown_to_payload(report_markdown, report_id=resolved_report_id)
            )
        elif report_markdown:
            original_payload = payload
            rebuilt_payload = _markdown_to_payload(
                report_markdown,
                report_id=resolved_report_id,
                title=payload.get("title"),
            )
            rebuilt_payload["metadata"] = {
                **rebuilt_payload.get("metadata", {}),
                **(payload.get("metadata") or {}),
            }
            _merge_figure_blocks(original_payload, rebuilt_payload)
            payload = _prepare_publication_payload(rebuilt_payload)
        payload = _auto_add_publication_parity_figures(
            payload,
            model_root=model_root,
            metadata_path=metadata_path,
        )
        rel_dir = operation_rel_path(
            OutputOperation.REPORTS,
            "qsaria_publication",
            resolved_report_id,
            session_state=getattr(agent, "session_state", None),
        )
        title = str(payload.get("title") or "QSARIA publication report")
        latex_payload, figure_files = _publication_figure_files(
            payload, report_dir=Path(S3.path(rel_dir))
        )
        markdown = (
            _payload_to_markdown(latex_payload)
            if figure_files
            else (report_markdown or _payload_to_markdown(latex_payload))
        )
        latex = render_report_payload_to_latex(latex_payload)
        notebook = _notebook_json(markdown, title=title)
        payload_json = json.dumps(latex_payload, indent=2, ensure_ascii=False) + "\n"
        manifest = {
            "report_id": resolved_report_id,
            "report_type": "qsaria_publication",
            "model_id": model_id or (payload.get("metadata") or {}).get("model_id"),
            "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "files": {
                "markdown": "report.md",
                "latex": "report.tex",
                "notebook": "report.ipynb",
                "payload": "report.payload.json",
                "manifest": "artifact_manifest.json",
                "zip": "publication_report_bundle.zip",
                "figures": sorted(figure_files),
            },
        }
        manifest_json = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        files: Dict[str, str | bytes] = {
            "report.md": markdown,
            "report.tex": latex,
            "report.ipynb": notebook,
            "report.payload.json": payload_json,
            "artifact_manifest.json": manifest_json,
            **figure_files,
        }
        files["publication_report_bundle.zip"] = _zip_bytes(files)

        session_files = {
            "markdown": _write_session_file(f"{rel_dir}/report.md", markdown, "w"),
            "latex": _write_session_file(f"{rel_dir}/report.tex", latex, "w"),
            "notebook": _write_session_file(f"{rel_dir}/report.ipynb", notebook, "w"),
            "payload": _write_session_file(f"{rel_dir}/report.payload.json", payload_json, "w"),
            "manifest": _write_session_file(
                f"{rel_dir}/artifact_manifest.json", manifest_json, "w"
            ),
            "zip": _write_session_file(
                f"{rel_dir}/publication_report_bundle.zip",
                files["publication_report_bundle.zip"],
                "wb",
            ),
        }
        if figure_files:
            session_files["figures"] = {
                name: _write_session_file(f"{rel_dir}/{name}", data, "wb")
                for name, data in figure_files.items()
            }
        result: Dict[str, Any] = {
            "exported": True,
            "report_id": resolved_report_id,
            "session_report_dir": S3.path(rel_dir),
            "session_files": session_files,
            "model_attachment": None,
            "report_payload": latex_payload,
        }
        if model_root:
            result["model_attachment"] = attach_publication_bundle_to_model(
                bundle=result,
                model_id=model_id
                or str((payload.get("metadata") or {}).get("model_id") or resolved_report_id),
                model_root=model_root,
                metadata_path=metadata_path,
            )
        if agent is not None:
            state = _get_report_state(agent)
            state["last_result"]["report_payload"] = latex_payload
            state["last_result"]["publication_bundle"] = result
        return result

    def fetch_publication_context_url(
        self,
        *,
        url: str,
        max_chars: int = 12000,
        timeout_seconds: int = 20,
        agent: Optional[Agent] = None,
    ) -> Dict[str, Any]:
        """Fetch a public web page and return a compact context packet for QSARIA reports."""
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Only absolute http(s) URLs are supported")
        capped_chars = max(1000, min(int(max_chars), 40000))
        request = Request(
            url,
            headers={
                "User-Agent": "ChemSpaceCopilot-QSARIA/1.0",
                "Accept": "text/html,text/plain,application/xhtml+xml,*/*;q=0.8",
            },
        )
        with urlopen(request, timeout=max(1, min(int(timeout_seconds), 60))) as response:
            content_type = response.headers.get("content-type", "")
            raw = response.read(capped_chars * 4)
        text = raw.decode("utf-8", errors="replace")
        title = ""
        if "html" in content_type.lower() or re.search(r"<html|<body|<title", text, flags=re.I):
            parser = _ReadableHTMLParser()
            parser.feed(text)
            title = parser.title
            readable = parser.readable_text(max_chars=capped_chars)
        else:
            readable = " ".join(text.split())[:capped_chars].strip()

        rel_path = operation_rel_path(
            OutputOperation.REPORTS,
            "qsaria_publication",
            "context_sources",
            f"{sanitize_path_part(parsed.netloc)}_{_utc_stamp()}.json",
            session_state=getattr(agent, "session_state", None),
        )
        payload = {
            "url": url,
            "title": title,
            "content_type": content_type,
            "text": readable,
            "fetched_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "usage_rule": "Use only explicit facts from this text; do not invent citations or claims.",
        }
        _write_session_file(rel_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "w")
        result = {
            "fetched": True,
            "url": url,
            "title": title,
            "content_type": content_type,
            "text_preview": readable,
            "text_char_count": len(readable),
            "artifact_path": S3.path(rel_path),
            "publication_context_packet": {
                "source_url": url,
                "source_title": title,
                "source_artifact_path": S3.path(rel_path),
                "source_excerpt": readable[: min(len(readable), 4000)],
            },
        }
        if agent is not None:
            state = _get_report_state(agent)
            sources = state["last_result"].setdefault("publication_context_sources", [])
            sources.append(result)
        return result
