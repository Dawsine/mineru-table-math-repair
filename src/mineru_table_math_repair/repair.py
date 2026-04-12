from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from markdownify import markdownify as html_to_markdown

from .models import RepairReport, TableRenderReport

TABLE_BLOCK_RE = re.compile(r"<table\b.*?</table>", flags=re.IGNORECASE | re.DOTALL)


@dataclass(slots=True)
class ExpandedCell:
    text: str
    rowspan: int
    colspan: int
    is_header: bool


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
                row.append(carried_cell)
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
            )
            for span_offset in range(colspan):
                row.append(cell)
                if rowspan > 1:
                    active_rowspans[column_index + span_offset] = (cell, rowspan - 1)
            column_index += colspan

        fill_active_spans()
        rows.append(row)

    column_count = max((len(row) for row in rows), default=0)
    for row in rows:
        if len(row) < column_count:
            row.extend(
                ExpandedCell(text="", rowspan=1, colspan=1, is_header=False)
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


def make_header_names(row: list[ExpandedCell]) -> list[str]:
    headers: list[str] = []
    for index, cell in enumerate(row, start=1):
        value = escape_pipe(cell.text)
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
        values = [escape_pipe(cell.text) for cell in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def summarize_column_headers(headers: list[str]) -> list[str]:
    if not headers:
        return []
    summaries: list[str] = []
    group_start = 0
    while group_start < len(headers):
        group_end = group_start
        while group_end + 1 < len(headers) and headers[group_end + 1] == headers[group_start]:
            group_end += 1
        if group_start == group_end:
            label = f"c{group_start + 1}"
        else:
            label = f"c{group_start + 1}-c{group_end + 1}"
        summaries.append(f"{label} = {headers[group_start] or '-'}")
        group_start = group_end + 1
    return summaries


def render_fallback_table(rows: list[list[ExpandedCell]], has_merged_cells: bool) -> str:
    header_row = rows[0] if rows else []
    headers = make_header_names(header_row) if header_row else []
    lines = [
        "Table (repaired from HTML)",
        "",
    ]
    if has_merged_cells:
        lines.append("Merged cells were expanded to preserve readability.")
        lines.append("")
    if headers:
        lines.append("Column map:")
        for header_summary in summarize_column_headers(headers):
            lines.append(f"- {header_summary}")
        lines.append("")
    for row_index, row in enumerate(rows[1:] if len(rows) > 1 else rows, start=1):
        parts = []
        for column_index, cell in enumerate(row, start=1):
            label = f"c{column_index}"
            value = cell.text or "-"
            value = value.replace("\n", " / ")
            parts.append(f"{label} = {value}")
        lines.append(f"- row {row_index}: " + " ; ".join(parts))
    return "\n".join(lines)


def render_table(table_html: str, table_index: int) -> tuple[str, TableRenderReport]:
    rows, has_merged_cells = parse_html_table(table_html)
    row_count = len(rows)
    column_count = max((len(row) for row in rows), default=0)
    if is_simple_pipe_table(rows, has_merged_cells):
        rendered = render_pipe_table(rows)
        mode = "pipe_table"
    else:
        rendered = render_fallback_table(rows, has_merged_cells)
        mode = "fallback_block"
    report = TableRenderReport(
        index=table_index,
        mode=mode,
        row_count=row_count,
        column_count=column_count,
        has_merged_cells=has_merged_cells,
    )
    return rendered, report


def repair_markdown_text(markdown_text: str, source_path: str = "<memory>") -> tuple[str, RepairReport]:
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
    repaired_text, report = repair_markdown_text(
        source_path.read_text(encoding="utf-8"),
        source_path=str(source_path),
    )
    output_path = derive_output_path(source_path, output_dir, suffix, in_place)
    output_path.write_text(repaired_text, encoding="utf-8")
    report.output_path = str(output_path)
    return report


def reports_to_json(reports: list[RepairReport]) -> str:
    return json.dumps([report.to_dict() for report in reports], indent=2, ensure_ascii=False)
