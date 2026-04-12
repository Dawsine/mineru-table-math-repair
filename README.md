# MinerU Table Math Repair

This tool targets a specific failure mode in MinerU-generated Markdown:
HTML tables that contain formulas, symbols, or multiline mathematical cells do
not render reliably in VS Code Markdown preview. The first prototype in this
repository repairs those table blocks into plain Markdown outputs that stay
readable outside HTML.

## Scope

- Scan MinerU Markdown files for embedded HTML `<table>` blocks.
- Parse table structure, including `rowspan` and `colspan`.
- Convert simple tables into Markdown pipe tables.
- Convert complex tables into a readable fallback block that avoids raw HTML.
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

The current prototype focuses on structural repair. It does not attempt full
OCR correction or symbolic normalization of broken formulas. The intent is to
eliminate the HTML rendering failure first, then iterate on formula-level
cleanup heuristics as separate work.
