from __future__ import annotations

import argparse
from pathlib import Path

from .repair import repair_markdown_file, reports_to_json


def collect_markdown_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        if path.is_dir():
            files.extend(sorted(candidate for candidate in path.rglob("*.md") if candidate.is_file()))
        elif path.is_file() and path.suffix.lower() == ".md":
            files.append(path)
    unique_files: list[Path] = []
    seen: set[Path] = set()
    for file_path in files:
        if file_path not in seen:
            unique_files.append(file_path)
            seen.add(file_path)
    return unique_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Repair MinerU HTML tables that break Markdown math rendering."
    )
    parser.add_argument("paths", nargs="+", help="Markdown files or directories to scan")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for repaired outputs",
    )
    parser.add_argument(
        "--suffix",
        default=".tablefixed",
        help="Suffix inserted before .md when not using --in-place",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the source Markdown files",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional JSON path for the repair summary",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    files = collect_markdown_files(args.paths)
    if not files:
        parser.error("No Markdown files were found in the provided paths.")

    reports = []
    for file_path in files:
        report = repair_markdown_file(
            source_path=file_path,
            output_dir=args.output_dir,
            suffix=args.suffix,
            in_place=args.in_place,
        )
        reports.append(report)
        print(
            f"{file_path} -> {report.output_path} "
            f"(tables={report.html_table_count}, replaced={report.replaced_table_count})"
        )

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(reports_to_json(reports), encoding="utf-8")
        print(f"report saved to {args.report_json}")
    return 0
