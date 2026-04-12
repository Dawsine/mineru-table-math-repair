from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from bs4 import BeautifulSoup
from bs4 import NavigableString
from markdownify import markdownify as html_to_markdown

from .models import RepairReport, TableRenderReport

TABLE_BLOCK_RE = re.compile(r"<table\b.*?</table>", flags=re.IGNORECASE | re.DOTALL)
INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\$)(.*?)(?<!\\)\$(?!\$)", flags=re.DOTALL)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
KATEX_CSS_PATH = PROJECT_ROOT / "node_modules" / "katex" / "dist" / "katex.min.css"


@dataclass(slots=True)
class ExpandedCell:
    text: str
    rowspan: int
    colspan: int
    is_header: bool
    is_anchor: bool


def normalize_cell_text(raw_text: str) -> str:
    text = raw_text.replace("\xa0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def cell_to_text(cell) -> str:
    inner_html = "".join(str(item) for item in cell.contents)
    has_child_tags = any(getattr(item, "name", None) is not None for item in cell.contents)
    if has_child_tags:
        rendered = html_to_markdown(inner_html, heading_style="ATX", bullets="-")
    else:
        rendered = cell.get_text("\n", strip=True)
    return normalize_cell_text(rendered)


def parse_html_table(table_html: str) -> tuple[list[list[ExpandedCell]], bool]:
    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table")
    if table is None:
        return [], False

    rows: list[list[ExpandedCell]] = []
    active_rowspans: dict[int, tuple[ExpandedCell, int]] = {}
    has_merged_cells = False

    for tr in table.find_all("tr"):
        row: list[ExpandedCell] = []
        column_index = 0

        def fill_active_spans() -> None:
            nonlocal column_index
            while column_index in active_rowspans:
                carried_cell, remaining = active_rowspans[column_index]
                row.append(
                    ExpandedCell(
                        text="",
                        rowspan=carried_cell.rowspan,
                        colspan=carried_cell.colspan,
                        is_header=carried_cell.is_header,
                        is_anchor=False,
                    )
                )
                if remaining <= 1:
                    del active_rowspans[column_index]
                else:
                    active_rowspans[column_index] = (carried_cell, remaining - 1)
                column_index += 1

        fill_active_spans()

        for raw_cell in tr.find_all(["th", "td"], recursive=False):
            fill_active_spans()
            rowspan = int(raw_cell.attrs.get("rowspan", 1))
            colspan = int(raw_cell.attrs.get("colspan", 1))
            has_merged_cells = has_merged_cells or rowspan > 1 or colspan > 1
            cell = ExpandedCell(
                text=cell_to_text(raw_cell),
                rowspan=rowspan,
                colspan=colspan,
                is_header=raw_cell.name.lower() == "th",
                is_anchor=True,
            )
            row.append(cell)
            for span_offset in range(1, colspan):
                row.append(
                    ExpandedCell(
                        text="",
                        rowspan=rowspan,
                        colspan=colspan,
                        is_header=cell.is_header,
                        is_anchor=False,
                    )
                )
                if rowspan > 1:
                    active_rowspans[column_index + span_offset] = (cell, rowspan - 1)
            if rowspan > 1:
                active_rowspans[column_index] = (cell, rowspan - 1)
            column_index += colspan

        fill_active_spans()
        rows.append(row)

    column_count = max((len(row) for row in rows), default=0)
    for row in rows:
        if len(row) < column_count:
            row.extend(
                ExpandedCell(
                    text="",
                    rowspan=1,
                    colspan=1,
                    is_header=False,
                    is_anchor=True,
                )
                for _ in range(column_count - len(row))
            )
    return rows, has_merged_cells


def is_simple_pipe_table(rows: list[list[ExpandedCell]], has_merged_cells: bool) -> bool:
    if has_merged_cells or len(rows) < 2:
        return False
    column_count = len(rows[0])
    if column_count == 0:
        return False
    for row in rows:
        if len(row) != column_count:
            return False
        for cell in row:
            if "\n" in cell.text:
                return False
    return True


def escape_pipe(text: str) -> str:
    return text.replace("|", "\\|").strip()


def normalize_pipe_cell_text(text: str) -> str:
    return escape_pipe(text.replace("\n", " / "))


def make_header_names(row: list[ExpandedCell]) -> list[str]:
    headers: list[str] = []
    for index, cell in enumerate(row, start=1):
        value = normalize_pipe_cell_text(cell.text)
        headers.append(value or f"col{index}")
    return headers


def render_pipe_table(rows: list[list[ExpandedCell]]) -> str:
    headers = make_header_names(rows[0])
    separator = ["---"] * len(headers)
    lines = [
        "Table (repaired from HTML)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in rows[1:]:
        values = [normalize_pipe_cell_text(cell.text) for cell in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def is_numeric_like(text: str) -> bool:
    candidate = text.strip().replace(",", "")
    if not candidate:
        return False
    return bool(re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?", candidate))


def infer_header_row_count(rows: list[list[ExpandedCell]], has_merged_cells: bool) -> int:
    if not rows:
        return 0
    if not has_merged_cells:
        return 1
    threshold = max(2, len(rows[0]) // 3)
    for row_index, row in enumerate(rows):
        numeric_count = sum(1 for cell in row if is_numeric_like(cell.text))
        if numeric_count >= threshold:
            return max(1, row_index)
    return min(2, len(rows))


def effective_header_text(row: list[ExpandedCell], column_index: int) -> str:
    cell = row[column_index]
    if cell.text:
        return cell.text
    for left_index in range(column_index - 1, -1, -1):
        candidate = row[left_index]
        if candidate.is_anchor and candidate.text and left_index + candidate.colspan > column_index:
            return candidate.text
    return ""


def render_flattened_pipe_table(rows: list[list[ExpandedCell]], has_merged_cells: bool) -> str:
    header_row_count = infer_header_row_count(rows, has_merged_cells)
    column_count = max((len(row) for row in rows), default=0)
    header_parts_by_column: list[list[str]] = []
    for column_index in range(column_count):
        parts: list[str] = []
        for row_index in range(header_row_count):
            text = normalize_pipe_cell_text(effective_header_text(rows[row_index], column_index))
            if text and (not parts or parts[-1] != text):
                parts.append(text)
        header_parts_by_column.append(parts)

    lines = [
        "Table (repaired from HTML)",
        "",
    ]

    if column_count >= 3:
        tail_parts = header_parts_by_column[1:]
        if tail_parts and all(len(parts) >= 2 for parts in tail_parts):
            common_prefix = tail_parts[0][0]
            if common_prefix and all(parts[0] == common_prefix for parts in tail_parts):
                lines.append(f"Super header: {common_prefix}")
                lines.append("")
                for parts in tail_parts:
                    del parts[0]

    headers = [" / ".join(parts) or f"col{column_index + 1}" for column_index, parts in enumerate(header_parts_by_column)]

    lines.extend(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * column_count) + " |",
        ]
    )
    for row in rows[header_row_count:]:
        values = [normalize_pipe_cell_text(cell.text) for cell in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_placeholder_row(row: list[ExpandedCell]) -> list[str]:
    rendered = [""] * len(row)
    for column_index, cell in enumerate(row):
        if not cell.is_anchor or not cell.text:
            continue
        target_index = column_index
        if cell.colspan > 1:
            target_index = min(len(row) - 1, column_index + cell.colspan // 2)
        rendered[target_index] = normalize_pipe_cell_text(cell.text)
    return rendered


def render_placeholder_pipe_table(rows: list[list[ExpandedCell]], has_merged_cells: bool) -> str:
    header_row_count = infer_header_row_count(rows, has_merged_cells)
    rendered_rows: list[list[str]] = []
    for row_index, row in enumerate(rows):
        if row_index < header_row_count:
            rendered_rows.append(build_placeholder_row(row))
        else:
            rendered_rows.append([normalize_pipe_cell_text(cell.text) for cell in row])

    column_count = max((len(row) for row in rendered_rows), default=0)
    if column_count == 0:
        return "Table (repaired from HTML)"

    lines = [
        "Table (repaired from HTML)",
        "",
        "| " + " | ".join(rendered_rows[0]) + " |",
        "| " + " | ".join(["---"] * column_count) + " |",
    ]
    for row in rendered_rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


@lru_cache(maxsize=2048)
def render_katex_formula(latex: str) -> str:
    script = """
const katex = require('./node_modules/katex/dist/katex.js');
const input = process.argv[1];
process.stdout.write(katex.renderToString(input, {throwOnError: false, output: 'htmlAndMathml'}));
"""
    result = subprocess.run(
        ["node", "-e", script, "--", latex],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def replace_inline_math_in_text(text: str) -> str | None:
    if "$" not in text:
        return None

    parts: list[str] = []
    cursor = 0
    replaced = False
    for match in INLINE_MATH_RE.finditer(text):
        parts.append(text[cursor : match.start()])
        latex = match.group(1).strip()
        try:
            parts.append(render_katex_formula(latex))
        except (subprocess.CalledProcessError, FileNotFoundError):
            parts.append(f"${latex}$")
        cursor = match.end()
        replaced = True
    if not replaced:
        return None
    parts.append(text[cursor:])
    return "".join(parts)


def render_katex_html_table(table_html: str) -> str:
    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table")
    if table is None:
        return table_html

    text_nodes = list(table.find_all(string=True))
    for text_node in text_nodes:
        if not isinstance(text_node, NavigableString):
            continue
        replacement_html = replace_inline_math_in_text(str(text_node))
        if replacement_html is None:
            continue
        fragment = BeautifulSoup(replacement_html, "html.parser")
        text_node.replace_with(*fragment.contents)
    return str(table)


def make_katex_css_href(output_path: Path | None) -> str:
    if output_path is None:
        return KATEX_CSS_PATH.as_posix()
    relative_path = os.path.relpath(KATEX_CSS_PATH, start=output_path.parent)
    return Path(relative_path).as_posix()


def inject_katex_css_link(markdown_text: str, css_href: str) -> str:
    if "katex.min.css" in markdown_text:
        return markdown_text

    link = f'<link rel="stylesheet" href="{css_href}">'
    if markdown_text.startswith("[TOC]"):
        return markdown_text.replace("[TOC]", f"[TOC]\n\n{link}", 1)
    return f"{link}\n\n{markdown_text}"


def render_table(table_html: str, table_index: int) -> tuple[str, TableRenderReport]:
    rows, has_merged_cells = parse_html_table(table_html)
    row_count = len(rows)
    column_count = max((len(row) for row in rows), default=0)
    if is_simple_pipe_table(rows, has_merged_cells):
        rendered = render_pipe_table(rows)
        mode = "pipe_table"
    elif has_merged_cells:
        rendered = render_katex_html_table(table_html)
        mode = "html_katex_table"
    else:
        rendered = render_flattened_pipe_table(rows, has_merged_cells)
        mode = "flattened_pipe_table"
    report = TableRenderReport(
        index=table_index,
        mode=mode,
        row_count=row_count,
        column_count=column_count,
        has_merged_cells=has_merged_cells,
    )
    return rendered, report


def repair_markdown_text(
    markdown_text: str,
    source_path: str = "<memory>",
    katex_css_href: str | None = None,
) -> tuple[str, RepairReport]:
    report = RepairReport(source_path=source_path)
    matches = list(TABLE_BLOCK_RE.finditer(markdown_text))
    report.html_table_count = len(matches)
    if not matches:
        return markdown_text, report

    repaired_parts: list[str] = []
    cursor = 0
    for table_index, match in enumerate(matches, start=1):
        repaired_parts.append(markdown_text[cursor : match.start()])
        rendered, table_report = render_table(match.group(0), table_index)
        repaired_parts.append(rendered)
        repaired_parts.append("\n\n")
        report.table_reports.append(table_report)
        cursor = match.end()
    repaired_parts.append(markdown_text[cursor:])
    report.replaced_table_count = len(report.table_reports)
    repaired_text = "".join(repaired_parts)
    if any(item.mode == "html_katex_table" for item in report.table_reports):
        repaired_text = inject_katex_css_link(repaired_text, katex_css_href or make_katex_css_href(None))
    repaired_text = re.sub(r"\n{4,}", "\n\n\n", repaired_text)
    return repaired_text, report


def derive_output_path(source_path: Path, output_dir: Path | None, suffix: str, in_place: bool) -> Path:
    if in_place:
        return source_path
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / f"{source_path.stem}{suffix}{source_path.suffix}"
    return source_path.with_name(f"{source_path.stem}{suffix}{source_path.suffix}")


def repair_markdown_file(
    source_path: Path,
    output_dir: Path | None = None,
    suffix: str = ".tablefixed",
    in_place: bool = False,
) -> RepairReport:
    source_path = source_path.resolve()
    output_path = derive_output_path(source_path, output_dir, suffix, in_place)
    repaired_text, report = repair_markdown_text(
        source_path.read_text(encoding="utf-8"),
        source_path=str(source_path),
        katex_css_href=make_katex_css_href(output_path),
    )
    output_path.write_text(repaired_text, encoding="utf-8")
    report.output_path = str(output_path)
    return report


def reports_to_json(reports: list[RepairReport]) -> str:
    return json.dumps([report.to_dict() for report in reports], indent=2, ensure_ascii=False)
