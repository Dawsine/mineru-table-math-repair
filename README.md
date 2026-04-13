# MinerU Postprocess

`mineru-postprocess` is a public post-processing toolbox for MinerU outputs.
It is intended to accumulate practical repair utilities for issues discovered
during real-world use of MinerU-generated Markdown and document conversion
artifacts.

The first released capability in this repository targets a concrete and common
failure mode: formulas inside MinerU-converted tables often fail to render
reliably in VS Code Markdown preview after conversion. The current tool repairs
that table-math rendering path while preserving as much table structure as
possible.

## First Release: Table Formula Rendering Repair

The current implementation lives in the Python module
`mineru_table_math_repair`. Its job is to post-process MinerU Markdown files
that contain embedded HTML `<table>` blocks with formulas, symbols, or
multiline mathematical cells.

Current repair strategy:

- scan MinerU Markdown files for embedded HTML `<table>` blocks;
- parse table structure, including `rowspan` and `colspan`;
- convert simple tables into Markdown pipe tables;
- preserve merged-header tables as HTML and replace inline `$...$` formulas
  inside table cells with KaTeX-rendered HTML;
- keep a flattened Markdown fallback for non-merged tables that still cannot be
  represented as ordinary pipe tables;
- write repaired outputs to sidecar files by default so the source corpus stays
  untouched during validation.

This repository currently focuses on renderability repair. It does not yet aim
to solve full OCR correction, symbolic normalization, or general MinerU output
cleanup beyond the table-formula failure mode.

## Repository Layout

```text
mineru-postprocess/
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

## Near-Term Direction

The repository name is intentionally broader than the current Python package.
That is deliberate: the repository is positioned as a MinerU post-processing
workspace, while `mineru_table_math_repair` remains the first concrete repair
module shipped here.
