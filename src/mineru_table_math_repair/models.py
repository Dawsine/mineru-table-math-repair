from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class TableRenderReport:
    index: int
    mode: str
    row_count: int
    column_count: int
    has_merged_cells: bool


@dataclass(slots=True)
class RepairReport:
    source_path: str
    output_path: str | None = None
    html_table_count: int = 0
    replaced_table_count: int = 0
    table_reports: list[TableRenderReport] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "source_path": self.source_path,
            "output_path": self.output_path,
            "html_table_count": self.html_table_count,
            "replaced_table_count": self.replaced_table_count,
            "table_reports": [
                {
                    "index": item.index,
                    "mode": item.mode,
                    "row_count": item.row_count,
                    "column_count": item.column_count,
                    "has_merged_cells": item.has_merged_cells,
                }
                for item in self.table_reports
            ],
        }
