# MinerU Table Math Repair

This tool targets a specific failure mode in MinerU-generated Markdown:
HTML tables that contain formulas, symbols, or multiline mathematical cells do
not render reliably in VS Code Markdown preview. The current strategy uses a
hybrid repair path so simple tables stay lightweight while structurally complex
tables keep their original layout.

## Scope

- Scan MinerU Markdown files for embedded HTML `<table>` blocks.
- Parse table structure, including `rowspan` and `colspan`.
- Convert simple tables into Markdown pipe tables.
- Preserve merged-header tables as HTML and replace inline `$...$` formulas
  inside table cells with KaTeX-rendered HTML.
- Keep a flattened Markdown fallback for non-merged tables that still cannot be
  represented as ordinary pipe tables.
- Write repaired outputs to sidecar files by default so the source corpus stays
  untouched during validation.

## Repository Layout

```text
mineru-table-math-repair/
  README.md
  requirements.txt
  .gitignore
  notes/
  src/
  experiments/
```

## Environment

Recommended Python version: `3.11+`

Install dependencies:

```bash
python -m pip install -r requirements.txt
npm install
```

## CLI

Repair one file into a sidecar Markdown file:

```bash
PYTHONPATH=src python -m mineru_table_math_repair \
  /path/to/paper.md
```

Repair a directory tree and collect outputs in a separate folder:

```bash
PYTHONPATH=src python -m mineru_table_math_repair \
  /path/to/library \
  --output-dir /tmp/repaired-library \
  --report-json /tmp/repair-report.json
```

By default, repaired files are written as `*.tablefixed.md`. Use `--in-place`
only after validating the output pattern on representative samples.

## Current Status

The current prototype focuses on renderability repair. It does not attempt full
OCR correction or symbolic normalization of broken formulas. The current
priority is:

- use Markdown pipe tables for the majority of ordinary tables;
- use HTML plus KaTeX only for the minority of tables whose merged structure
  would be damaged by Markdown conversion.
