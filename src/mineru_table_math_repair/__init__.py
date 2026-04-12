"""Repair MinerU HTML tables that break Markdown math rendering."""

from .repair import RepairReport, repair_markdown_file, repair_markdown_text

__all__ = ["RepairReport", "repair_markdown_file", "repair_markdown_text"]
