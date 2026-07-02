#!/usr/bin/env python
# coding: utf-8
"""
Canonical QSAR LaTeX report rendering utilities.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

LATEX_PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{amsmath}
\usepackage{geometry}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{tabularx}
\usepackage{graphicx}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage{hyperref}
\usepackage{xurl}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{titlesec}
\usepackage{placeins}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcommand{\panelcaption}[2]{\par\smallskip\makebox[\linewidth][c]{\small\textbf{(#1)}~#2}}
\geometry{margin=2.5cm}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.6em}
\setlength{\emergencystretch}{3em}
\sloppy
\titleformat{\section}{\large\bfseries}{}{0pt}{}
\titleformat{\subsection}{\normalsize\bfseries}{}{0pt}{}
\begin{document}
"""

LATEX_UNICODE_REPLACEMENTS = {
    "≤": r"\(\leq\)",
    "≥": r"\(\geq\)",
    "±": r"\(\pm\)",
    "×": r"\(\times\)",
    "Δ": r"\(\Delta\)",
    "δ": r"\(\delta\)",
    "µ": r"\(\mu\)",
    "μ": r"\(\mu\)",
    "²": r"\textsuperscript{2}",
    "³": r"\textsuperscript{3}",
    "−": "-",
    "–": "--",
    "—": "---",
    "→": r"\(\rightarrow\)",
    "≈": r"\(\approx\)",
    "✅": r"\textcolor{green!50!black}{PASS}",
    "❌": r"\textcolor{red!70!black}{FAIL}",
    "🥇": "1.",
    "🥈": "2.",
    "🥉": "3.",
}

FRENCH_MONTHS = {
    1: "janvier",
    2: "février",
    3: "mars",
    4: "avril",
    5: "mai",
    6: "juin",
    7: "juillet",
    8: "août",
    9: "septembre",
    10: "octobre",
    11: "novembre",
    12: "décembre",
}

ENGLISH_MONTHS = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December",
}

COMPACT_PUBLICATION_SUBSECTIONS_TO_DROP = {
    "artifacts",
    "artefacts",
    "domaines d'applicabilite",
    "domaines d'applicabilité",
    "domaine d'applicabilite",
    "domaine d'applicabilité",
    "applicability domain",
    "domain of applicability",
    "evaluation de gouvernance",
    "évaluation de gouvernance",
    "gouvernance",
}


def escape_latex(text: Any) -> str:
    if text is None:
        return ""
    value = str(text)
    raw_tokens: Dict[str, str] = {}
    for index, (old, raw) in enumerate(LATEX_UNICODE_REPLACEMENTS.items()):
        if old in value:
            token = f"@@LATEXRAW{index}@@"
            value = value.replace(old, token)
            raw_tokens[token] = raw
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    for token, raw in raw_tokens.items():
        value = value.replace(token, raw)
    return value


def _report_language(payload: Dict[str, Any]) -> str:
    metadata = payload.get("metadata", {}) or {}
    raw = (
        str(
            metadata.get("language")
            or metadata.get("report_language")
            or metadata.get("REPORT_LANGUAGE")
            or ""
        )
        .strip()
        .lower()
    )
    if raw.startswith(("en", "english", "anglais")):
        return "english"
    if raw.startswith(("fr", "french", "francais", "français")):
        return "french"
    headings = " ".join(
        str(section.get("title", "")) for section in payload.get("sections", []) or []
    )
    headings = f"{payload.get('title', '')} {headings}".lower()
    if "materials and methods" in headings or ("results" in headings and "discussion" in headings):
        return "english"
    return "french"


def _format_report_date(value: Any, *, language: str = "french") -> str:
    raw = str(value or "").strip()
    for pattern in ("%Y%m%d_%H%M%S", "%Y%m%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(raw.rstrip("Z"), pattern)
            if language == "english":
                date = f"{parsed.day} {ENGLISH_MONTHS[parsed.month]} {parsed.year}"
                if "%H" in pattern:
                    return f"{date} at {parsed.hour:02d}:{parsed.minute:02d}"
                return date
            date = f"{parsed.day} {FRENCH_MONTHS[parsed.month]} {parsed.year}"
            if "%H" in pattern:
                return f"{date} à {parsed.hour:02d} h {parsed.minute:02d} min"
            return date
        except ValueError:
            continue
    return raw


def _latex_label(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9:.-]+", "-", str(value or "")).strip("-")


def _plain_heading(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s*", "", text)
    return text


def _drop_compact_publication_heading(value: Any) -> bool:
    title = _plain_heading(value)
    if title in COMPACT_PUBLICATION_SUBSECTIONS_TO_DROP:
        return True
    if title in {
        "fichiers générés",
        "fichiers generes",
        "generated files",
        "reproducibility",
        "reproductibilité",
        "reproductibilite",
    }:
        return True
    has_artifacts = "artifact" in title or "artefact" in title
    has_files = "file" in title or "fichier" in title or "generated" in title
    return has_artifacts and has_files


def _table_widths(num_cols: int, column_widths: List[Any] | None = None) -> List[float]:
    if column_widths and len(column_widths) == num_cols:
        widths = []
        for width in column_widths:
            match = re.search(r"\d+(?:\.\d+)?", str(width))
            widths.append(float(match.group(0)) if match else 0)
        if all(width > 0 for width in widths):
            total = sum(widths)
            return [width / total * 0.92 for width in widths] if total > 0.94 else widths
    if num_cols >= 6:
        remaining = max(0.42, 0.91 - 0.31)
        return [0.13, 0.18, *([remaining / (num_cols - 2)] * (num_cols - 2))]
    return [min(0.34, max(0.10, 0.92 / num_cols))] * num_cols


def _render_table(
    columns: List[str],
    rows: List[List[str]],
    *,
    caption: Any = None,
    label: Any = None,
    column_widths: List[Any] | None = None,
) -> str:
    if not columns and rows and len(rows[0]) > 1:
        columns = [str(cell) for cell in rows[0]]
        rows = rows[1:]
    num_cols = max(len(columns), 1)
    widths = _table_widths(num_cols, column_widths)
    colspec = "@{}" + "".join([f"L{{{width:.2f}\\textwidth}}" for width in widths]) + "@{}"
    spacing = "1pt" if num_cols >= 6 else "2pt"
    header = (
        " & ".join(_render_inline_markdown(column) for column in columns) + r" \\"
        if columns
        else r"\multicolumn{1}{l}{Aucune colonne disponible} \\"
    )
    normalized_rows = []
    for row in rows:
        row_values = [str(cell) for cell in (row or [])[:num_cols]]
        row_values.extend([""] * (num_cols - len(row_values)))
        normalized_rows.append(row_values)
    body_rows = "\n".join(
        " & ".join(_render_inline_markdown(cell) for cell in row) + r" \\"
        for row in normalized_rows
    )
    return "\n".join(
        [
            line
            for line in [
                r"\renewcommand{\arraystretch}{1.2}",
                r"\begingroup",
                r"\small",
                rf"\setlength{{\tabcolsep}}{{{spacing}}}",
                r"\begin{longtable}{" + colspec + "}",
                (
                    r"\caption{"
                    + _render_inline_markdown(caption)
                    + "}"
                    + (r"\label{" + _latex_label(label) + "}" if label else "")
                    + r"\\"
                    if caption
                    else ""
                ),
                r"\toprule",
                header,
                r"\midrule",
                body_rows or rf"\multicolumn{{{num_cols}}}{{l}}{{Aucune donnee disponible}} \\",
                r"\bottomrule",
                r"\end{longtable}",
                r"\endgroup",
            ]
            if line
        ]
    )


def _render_kv_list(items: List[List[str]]) -> str:
    if not items:
        return r"\textit{Aucune information disponible.}"
    lines = [
        r"\begin{tabularx}{\textwidth}{>{\bfseries}p{0.32\textwidth}X}",
        r"\toprule",
        r"Champ & Valeur \\",
        r"\midrule",
    ]
    for item in items:
        if isinstance(item, dict):
            key = item.get("key") or item.get("label") or item.get("field") or ""
            value = item.get("value") or item.get("path") or ""
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            key, value = item[0], item[1]
        else:
            key, value = "", item
        lines.append(f"{_render_inline_markdown(key)} & {_render_inline_markdown(value)} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabularx}"])
    return "\n".join(lines)


def _latex_path(path: Any) -> str:
    return r"\detokenize{" + str(path or "") + "}"


def _render_code_text(text: Any) -> str:
    value = str(text or "")
    if "/" in value or len(value) > 40:
        return r"\path{" + value.replace("{", r"\{").replace("}", r"\}") + "}"
    return r"\texttt{" + escape_latex(value) + "}"


def _render_figure_grid(block: Dict[str, Any]) -> str:
    figures = block.get("items") or block.get("figures") or []
    if not figures:
        return ""
    caption = block.get("caption") or block.get("title") or ""
    lines = [r"\begin{figure}[htbp]", r"\centering"]
    if len(figures) == 1:
        figure = figures[0]
        path = figure.get("path") or figure.get("image_path") or figure.get("artifact_path") or ""
        lines.append(
            r"\includegraphics[width=0.86\textwidth,keepaspectratio]{" + _latex_path(path) + "}"
        )
        figure_caption = figure.get("caption") or figure.get("name") or ""
        if figure_caption:
            lines.append(r"\panelcaption{A}{" + _render_inline_markdown(figure_caption) + "}")
    else:
        for index, figure in enumerate(figures[:2]):
            path = (
                figure.get("path") or figure.get("image_path") or figure.get("artifact_path") or ""
            )
            label = figure.get("panel") or chr(ord("A") + index)
            figure_caption = figure.get("caption") or figure.get("name") or ""
            lines.extend(
                [
                    r"\begin{minipage}[t]{0.49\textwidth}",
                    r"\centering",
                    r"\includegraphics[height=0.30\textheight,keepaspectratio]{"
                    + _latex_path(path)
                    + "}",
                    r"\panelcaption{"
                    + escape_latex(label)
                    + "}{"
                    + _render_inline_markdown(figure_caption)
                    + "}",
                    r"\end{minipage}" + (r"\hfill" if index == 0 else ""),
                ]
            )
    if caption:
        lines.append(r"\caption{" + _render_inline_markdown(caption) + "}")
    if block.get("label"):
        lines.append(r"\label{" + escape_latex(block.get("label")) + "}")
    lines.extend([r"\end{figure}", r"\FloatBarrier"])
    return "\n".join(lines)


def _render_inline_markdown(text: Any) -> str:
    value = str(text or "")
    value = re.sub(r"<file>(.*?)</file>", r"`\1`", value, flags=re.DOTALL)
    pieces = re.split(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*)", value)
    rendered: List[str] = []
    for piece in pieces:
        if not piece:
            continue
        if piece.startswith("`") and piece.endswith("`"):
            rendered.append(_render_code_text(piece[1:-1]))
        elif piece.startswith("**") and piece.endswith("**"):
            rendered.append(r"\textbf{" + escape_latex(piece[2:-2]) + "}")
        elif piece.startswith("*") and piece.endswith("*"):
            rendered.append(r"\textit{" + escape_latex(piece[1:-1]) + "}")
        else:
            rendered.append(escape_latex(piece))
    return "".join(rendered)


def _markdown_table(
    lines: List[str], start: int, *, caption: str | None = None
) -> tuple[str, int] | None:
    if start + 1 >= len(lines):
        return None
    first = lines[start].strip()
    second = lines[start + 1].strip()
    if not (first.startswith("|") and first.endswith("|") and second.startswith("|")):
        return None
    separator_cells = [cell.strip() for cell in second.strip("|").split("|")]
    if not separator_cells or not all(
        set(cell) <= {"-", ":"} and "-" in cell for cell in separator_cells
    ):
        return None
    columns = [cell.strip() for cell in first.strip("|").split("|")]
    rows: List[List[str]] = []
    cursor = start + 2
    while cursor < len(lines):
        line = lines[cursor].strip()
        if not (line.startswith("|") and line.endswith("|")):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
        cursor += 1
    caption_cursor = cursor
    while caption is None and caption_cursor < len(lines) and not lines[caption_cursor].strip():
        caption_cursor += 1
    if caption is None and caption_cursor < len(lines):
        caption_match = re.match(r"^\*([^*]+)\*$", lines[caption_cursor].strip())
        if caption_match:
            caption = caption_match.group(1).strip()
            cursor = caption_cursor + 1
    return (
        _render_table(columns, rows, caption=caption, label=f"tab:{caption}" if caption else None),
        cursor,
    )


def _render_markdown_text(text: Any, *, compact_publication: bool = False) -> str:
    lines = str(text or "").splitlines()
    output: List[str] = []
    paragraph: List[str] = []
    bullet_items: List[str] = []
    numbered_items: List[str] = []
    pending_table_caption: str | None = None
    skipping_subsection = False

    def flush_paragraph() -> None:
        if paragraph:
            output.append(
                _render_inline_markdown(" ".join(item.strip() for item in paragraph).strip()) + "\n"
            )
            paragraph.clear()

    def flush_bullets() -> None:
        if bullet_items:
            output.append(r"\begin{itemize}[leftmargin=1.5em]")
            output.extend(r"\item " + _render_inline_markdown(item) for item in bullet_items)
            output.append(r"\end{itemize}")
            bullet_items.clear()

    def flush_numbered() -> None:
        if numbered_items:
            output.append(r"\begin{enumerate}[leftmargin=1.5em]")
            output.extend(r"\item " + _render_inline_markdown(item) for item in numbered_items)
            output.append(r"\end{enumerate}")
            numbered_items.clear()

    cursor = 0
    while cursor < len(lines):
        raw_line = lines[cursor]
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            flush_bullets()
            flush_numbered()
            cursor += 1
            continue
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if skipping_subsection and heading_match:
            skipping_subsection = False
        if skipping_subsection:
            cursor += 1
            continue
        table = _markdown_table(lines, cursor, caption=pending_table_caption)
        if table is not None:
            flush_paragraph()
            flush_bullets()
            flush_numbered()
            table_latex, cursor = table
            output.append(table_latex)
            pending_table_caption = None
            continue
        if heading_match:
            flush_paragraph()
            flush_bullets()
            flush_numbered()
            heading = heading_match.group(2)
            if compact_publication and _drop_compact_publication_heading(heading):
                pending_table_caption = None
                skipping_subsection = True
                cursor += 1
                continue
            command = (
                r"\section*"
                if compact_publication and _plain_heading(heading) == "references"
                else r"\subsection*"
            )
            output.append(command + "{" + escape_latex(heading) + "}")
            pending_table_caption = heading
            cursor += 1
            continue
        bullet_match = re.match(r"^[-*]\s+(.+)$", line)
        if bullet_match:
            flush_paragraph()
            flush_numbered()
            bullet_items.append(bullet_match.group(1))
            cursor += 1
            continue
        numbered_match = re.match(r"^\d+[.)]\s+(.+)$", line)
        if numbered_match:
            flush_paragraph()
            flush_bullets()
            numbered_items.append(numbered_match.group(1))
            cursor += 1
            continue
        flush_bullets()
        flush_numbered()
        paragraph.append(raw_line)
        pending_table_caption = None
        cursor += 1

    flush_paragraph()
    flush_bullets()
    flush_numbered()
    return "\n".join(output)


def _coerce_table_columns(block: Dict[str, Any]) -> List[str]:
    columns = block.get("columns") or block.get("headers") or []
    if isinstance(columns, str):
        columns = [columns]
    return [str(column) for column in columns]


def _coerce_table_rows(block: Dict[str, Any]) -> List[List[str]]:
    rows = block.get("rows") or []
    normalized = []
    for row in rows:
        if isinstance(row, (list, tuple)):
            normalized.append([str(cell) for cell in row])
        else:
            normalized.append([str(row)])
    return normalized


def _coerce_table_widths(block: Dict[str, Any]) -> List[Any] | None:
    widths = block.get("column_widths") or block.get("widths")
    return list(widths) if isinstance(widths, (list, tuple)) else None


def _skip_compact_publication_section(payload: Dict[str, Any], section: Dict[str, Any]) -> bool:
    if not _is_compact_publication(payload):
        return False
    return _drop_compact_publication_heading(section.get("title"))


def _is_compact_publication(payload: Dict[str, Any]) -> bool:
    return payload.get("report_type") in {"qsaria_publication", "publication"}


def render_report_payload_to_latex(payload: Dict[str, Any]) -> str:
    title = escape_latex(payload.get("title", "Rapport QSAR"))
    intro = _render_markdown_text(payload.get("intro", ""), compact_publication=False)
    metadata = payload.get("metadata", {}) or {}
    language = _report_language(payload)
    parts: List[str] = [
        LATEX_PREAMBLE.replace(r"\usepackage[french]{babel}", rf"\usepackage[{language}]{{babel}}")
    ]
    compact_publication = _is_compact_publication(payload)
    sections = payload.get("sections", []) or []
    has_intro_section = any(
        _plain_heading(section.get("title")) == "introduction" for section in sections
    )

    parts.extend(
        [
            rf"\title{{{title}}}",
            r"\author{ChemSpaceCopilot}",
            rf"\date{{{escape_latex(_format_report_date(metadata.get('generated_date', metadata.get('trained_date', '')), language=language))}}}",
            r"\maketitle",
        ]
    )
    if intro:
        if compact_publication and not has_intro_section:
            parts.append(r"\section*{Introduction}")
        parts.append(intro + "\n")

    if metadata.get("final_status"):
        parts.append(
            r"\noindent\textbf{Statut final :} " + escape_latex(metadata["final_status"]) + "\n"
        )

    for section in sections:
        if _skip_compact_publication_section(payload, section):
            continue
        parts.append(r"\section*{" + escape_latex(section.get("title", "")) + "}")
        for block in section.get("blocks", []):
            block_title = block.get("title")
            if block_title:
                parts.append(r"\subsection*{" + escape_latex(block_title) + "}")
            block_type = block.get("type")
            if block_type == "paragraph":
                parts.append(
                    _render_markdown_text(
                        block.get("text", ""),
                        compact_publication=compact_publication,
                    )
                    + "\n"
                )
            elif block_type == "subheading":
                parts.append(r"\subsection*{" + escape_latex(block.get("text", "")) + "}")
            elif block_type == "bullets":
                items = block.get("items", []) or []
                parts.append(r"\begin{itemize}[leftmargin=1.5em]")
                parts.extend(r"\item " + _render_inline_markdown(item) for item in items)
                parts.append(r"\end{itemize}")
            elif block_type == "list":
                items = block.get("items", []) or []
                parts.append(r"\begin{itemize}[leftmargin=1.5em]")
                parts.extend(r"\item " + _render_inline_markdown(item) for item in items)
                parts.append(r"\end{itemize}")
            elif block_type == "kv_list":
                parts.append(_render_kv_list(block.get("items", []) or []))
            elif block_type == "table":
                parts.append(
                    _render_table(
                        _coerce_table_columns(block),
                        _coerce_table_rows(block),
                        caption=block.get("caption"),
                        label=block.get("label"),
                        column_widths=_coerce_table_widths(block),
                    )
                )
            elif block_type in {"figure", "figures", "figure_grid"}:
                parts.append(_render_figure_grid(block))
            elif block_type == "files":
                items = block.get("items", []) or []
                parts.append(r"\begin{itemize}[leftmargin=1.5em]")
                for item in items:
                    label = escape_latex(item.get("label", "Fichier"))
                    path = _render_code_text(item.get("path", ""))
                    parts.append(r"\item \textbf{" + label + "} : " + path)
                parts.append(r"\end{itemize}")

    parts.append(r"\end{document}")
    return "\n".join(parts)


def write_latex_report(payload: Dict[str, Any], output_path: str) -> Dict[str, Any]:
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_report_payload_to_latex(payload))
    return {"report_path": str(destination), "report_type": payload.get("report_type")}


def write_payload_json(payload: Dict[str, Any], output_path: str) -> Dict[str, Any]:
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return {"payload_path": str(destination), "report_type": payload.get("report_type")}
