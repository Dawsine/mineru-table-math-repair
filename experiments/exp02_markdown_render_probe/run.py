from __future__ import annotations

import subprocess
from pathlib import Path

from latex2mathml.converter import convert


PROJECT_ROOT = Path(__file__).resolve().parents[2]
KATEX_CSS_HREF = "../../../node_modules/katex/dist/katex.min.css"


MATHML_STYLE = (
    "font-family: 'KaTeX_Math', 'KaTeX_Main', 'Latin Modern Math', "
    "'STIX Two Math', 'Cambria Math', 'Times New Roman', serif; "
    "font-size: 1.08em; line-height: 1;"
)


def inline_mathml(latex: str) -> str:
    mathml = convert(latex)
    return mathml.replace("<math ", f'<math style="{MATHML_STYLE}" ', 1)


def inline_katex(latex: str) -> str:
    script = """
const katex = require('./node_modules/katex/dist/katex.js');
const input = process.argv[1];
process.stdout.write(katex.renderToString(input, {throwOnError: false, output: 'htmlAndMathml'}));
"""
    result = subprocess.run(
        ["node", "-e", script, latex],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def build_html_case1_mathml() -> str:
    deformation_ut = inline_mathml(r"F = [\lambda\ 0\ 0;\ 0\ 1/\sqrt{\lambda}\ 0;\ 0\ 0\ 1/\sqrt{\lambda}]")
    deformation_et = inline_mathml(r"F = [\lambda\ 0\ 0;\ 0\ \lambda\ 0;\ 0\ 0\ 1/\lambda^2]")
    deformation_ps = inline_mathml(r"F = [\lambda\ 0\ 0;\ 0\ 1\ 0;\ 0\ 0\ 1/\lambda]")
    output_ut = inline_mathml(
        r"\sigma_1 = -\lambda_2 \frac{\partial \psi}{\partial \lambda_2} + \lambda_1 \frac{\partial \psi}{\partial \lambda_1}"
    )
    output_et = inline_mathml(
        r"\sigma_1 = \sigma_2 = -\lambda_3 \frac{\partial \psi}{\partial \lambda_3} + \lambda_1 \frac{\partial \psi}{\partial \lambda_1}"
    )
    output_ps_1 = inline_mathml(
        r"\sigma_1 = -\lambda_3 \frac{\partial \psi}{\partial \lambda_3} + \lambda_1 \frac{\partial \psi}{\partial \lambda_1}"
    )
    output_ps_2 = inline_mathml(
        r"\sigma_2 = -\lambda_3 \frac{\partial \psi}{\partial \lambda_3} + \lambda_2 \frac{\partial \psi}{\partial \lambda_2}"
    )
    return (
        "<table><tr><td>Type</td><td>Deformation</td><td>Relevant experimental output</td></tr>"
        f"<tr><td>Uniaxial tension (UT)</td><td>{deformation_ut}</td><td>{output_ut}</td></tr>"
        f"<tr><td>Equibiaxial tension (ET)</td><td>{deformation_et}</td><td>{output_et}</td></tr>"
        f"<tr><td>Pure shear stress (PS)</td><td>{deformation_ps}</td><td>{output_ps_1} {output_ps_2}</td></tr></table>"
    )


def build_html_case1_katex() -> str:
    deformation_ut = inline_katex(r"F = [\lambda\ 0\ 0;\ 0\ 1/\sqrt{\lambda}\ 0;\ 0\ 0\ 1/\sqrt{\lambda}]")
    deformation_et = inline_katex(r"F = [\lambda\ 0\ 0;\ 0\ \lambda\ 0;\ 0\ 0\ 1/\lambda^2]")
    deformation_ps = inline_katex(r"F = [\lambda\ 0\ 0;\ 0\ 1\ 0;\ 0\ 0\ 1/\lambda]")
    output_ut = inline_katex(
        r"\sigma_1 = -\lambda_2 \frac{\partial \psi}{\partial \lambda_2} + \lambda_1 \frac{\partial \psi}{\partial \lambda_1}"
    )
    output_et = inline_katex(
        r"\sigma_1 = \sigma_2 = -\lambda_3 \frac{\partial \psi}{\partial \lambda_3} + \lambda_1 \frac{\partial \psi}{\partial \lambda_1}"
    )
    output_ps_1 = inline_katex(
        r"\sigma_1 = -\lambda_3 \frac{\partial \psi}{\partial \lambda_3} + \lambda_1 \frac{\partial \psi}{\partial \lambda_1}"
    )
    output_ps_2 = inline_katex(
        r"\sigma_2 = -\lambda_3 \frac{\partial \psi}{\partial \lambda_3} + \lambda_2 \frac{\partial \psi}{\partial \lambda_2}"
    )
    return (
        "<table><tr><td>Type</td><td>Deformation</td><td>Relevant experimental output</td></tr>"
        f"<tr><td>Uniaxial tension (UT)</td><td>{deformation_ut}</td><td>{output_ut}</td></tr>"
        f"<tr><td>Equibiaxial tension (ET)</td><td>{deformation_et}</td><td>{output_et}</td></tr>"
        f"<tr><td>Pure shear stress (PS)</td><td>{deformation_ps}</td><td>{output_ps_1} {output_ps_2}</td></tr></table>"
    )


def build_html_case2_mathml() -> str:
    energy = inline_mathml(
        r"\hat{\Psi}^{\mathrm{KAN}} = a[(b\bar{s}+1)^2 + c\cosh(d I_1 + e) + f]^3"
    )
    a_label = inline_mathml(r"a")
    b_label = inline_mathml(r"b")
    c_label = inline_mathml(r"c")
    d_label = inline_mathml(r"d")
    ef_label = inline_mathml(r"e,\,f")
    return (
        "<table><tr><td rowspan=\"2\">Left out</td>"
        f"<td colspan=\"5\">Strain energy function {energy}</td></tr>"
        f"<tr><td>{a_label} [MPa]</td><td>{b_label} [-]</td><td>{c_label} [-]</td><td>{d_label} [-]</td><td>{ef_label} [-]</td></tr>"
        "<tr><td>Shore 00-10</td><td>9.6046</td><td>0.3722</td><td>0.2392</td><td>0.0092</td><td>0.0805, -0.3287</td></tr>"
        "<tr><td>Shore 00-20</td><td>6.4998</td><td>0.3427</td><td>0.4190</td><td>0.0100</td><td>0.0800, -0.6707</td></tr></table>"
    )


def build_html_case2_katex() -> str:
    energy = inline_katex(
        r"\hat{\Psi}^{\mathrm{KAN}} = a[(b\bar{s}+1)^2 + c\cosh(d I_1 + e) + f]^3"
    )
    a_label = inline_katex(r"a")
    b_label = inline_katex(r"b")
    c_label = inline_katex(r"c")
    d_label = inline_katex(r"d")
    ef_label = inline_katex(r"e,\,f")
    return (
        "<table><tr><td rowspan=\"2\">Left out</td>"
        f"<td colspan=\"5\">Strain energy function {energy}</td></tr>"
        f"<tr><td>{a_label} [MPa]</td><td>{b_label} [-]</td><td>{c_label} [-]</td><td>{d_label} [-]</td><td>{ef_label} [-]</td></tr>"
        "<tr><td>Shore 00-10</td><td>9.6046</td><td>0.3722</td><td>0.2392</td><td>0.0092</td><td>0.0805, -0.3287</td></tr>"
        "<tr><td>Shore 00-20</td><td>6.4998</td><td>0.3427</td><td>0.4190</td><td>0.0100</td><td>0.0800, -0.6707</td></tr></table>"
    )


def build_probe_markdown() -> str:
    case1_html_mathml = build_html_case1_mathml()
    case1_html_katex = build_html_case1_katex()
    case2_html_mathml = build_html_case2_mathml()
    case2_html_katex = build_html_case2_katex()
    return f"""[TOC]

# Renderability Probe

<link rel="stylesheet" href="{KATEX_CSS_HREF}">

This file compares identical table content across different markup styles in the
current preview environment. The KaTeX variants load the same CSS family used by
KaTeX-rendered Markdown math, while preserving the original HTML table structure.

## Case 1: Simple 3-column formula table

### Variant A: Original HTML table

<table><tr><td>Type</td><td>Deformation</td><td>Relevant experimental output</td></tr><tr><td>Uniaxial tension (UT)</td><td>$F = [\\lambda\\ 0\\ 0;\\ 0\\ 1/\\sqrt{{\\lambda}}\\ 0;\\ 0\\ 0\\ 1/\\sqrt{{\\lambda}}]$</td><td>$\\sigma_1 = -\\lambda_2 \\frac{{\\partial \\psi}}{{\\partial \\lambda_2}} + \\lambda_1 \\frac{{\\partial \\psi}}{{\\partial \\lambda_1}}$</td></tr><tr><td>Equibiaxial tension (ET)</td><td>$F = [\\lambda\\ 0\\ 0;\\ 0\\ \\lambda\\ 0;\\ 0\\ 0\\ 1/\\lambda^2]$</td><td>$\\sigma_1 = \\sigma_2 = -\\lambda_3 \\frac{{\\partial \\psi}}{{\\partial \\lambda_3}} + \\lambda_1 \\frac{{\\partial \\psi}}{{\\partial \\lambda_1}}$</td></tr><tr><td>Pure shear stress (PS)</td><td>$F = [\\lambda\\ 0\\ 0;\\ 0\\ 1\\ 0;\\ 0\\ 0\\ 1/\\lambda]$</td><td>$\\sigma_1 = -\\lambda_3 \\frac{{\\partial \\psi}}{{\\partial \\lambda_3}} + \\lambda_1 \\frac{{\\partial \\psi}}{{\\partial \\lambda_1}}$; $\\sigma_2 = -\\lambda_3 \\frac{{\\partial \\psi}}{{\\partial \\lambda_3}} + \\lambda_2 \\frac{{\\partial \\psi}}{{\\partial \\lambda_2}}$</td></tr></table>

### Variant B: HTML table with MathML formulas

{case1_html_mathml}

### Variant C: HTML table with KaTeX formulas and CSS

{case1_html_katex}

### Variant D: Markdown pipe table

| Type | Deformation | Relevant experimental output |
| --- | --- | --- |
| Uniaxial tension (UT) | $F = [\\lambda\\ 0\\ 0;\\ 0\\ 1/\\sqrt{{\\lambda}}\\ 0;\\ 0\\ 0\\ 1/\\sqrt{{\\lambda}}]$ | $\\sigma_1 = -\\lambda_2 \\frac{{\\partial \\psi}}{{\\partial \\lambda_2}} + \\lambda_1 \\frac{{\\partial \\psi}}{{\\partial \\lambda_1}}$ |
| Equibiaxial tension (ET) | $F = [\\lambda\\ 0\\ 0;\\ 0\\ \\lambda\\ 0;\\ 0\\ 0\\ 1/\\lambda^2]$ | $\\sigma_1 = \\sigma_2 = -\\lambda_3 \\frac{{\\partial \\psi}}{{\\partial \\lambda_3}} + \\lambda_1 \\frac{{\\partial \\psi}}{{\\partial \\lambda_1}}$ |
| Pure shear stress (PS) | $F = [\\lambda\\ 0\\ 0;\\ 0\\ 1\\ 0;\\ 0\\ 0\\ 1/\\lambda]$ | $\\sigma_1 = -\\lambda_3 \\frac{{\\partial \\psi}}{{\\partial \\lambda_3}} + \\lambda_1 \\frac{{\\partial \\psi}}{{\\partial \\lambda_1}}$ ; $\\sigma_2 = -\\lambda_3 \\frac{{\\partial \\psi}}{{\\partial \\lambda_3}} + \\lambda_2 \\frac{{\\partial \\psi}}{{\\partial \\lambda_2}}$ |

## Case 2: Merged-header parameter table

### Variant A: Original HTML table

<table><tr><td rowspan="2">Left out</td><td colspan="5">Strain energy function $\\hat{{\\Psi}}^{{\\mathrm{{KAN}}}} = a[(b\\bar{{s}}+1)^2 + c\\cosh(d I_1 + e) + f]^3$</td></tr><tr><td>$a$ [MPa]</td><td>$b$ [-]</td><td>$c$ [-]</td><td>$d$ [-]</td><td>$e$, $f$ [-]</td></tr><tr><td>Shore 00-10</td><td>9.6046</td><td>0.3722</td><td>0.2392</td><td>0.0092</td><td>0.0805, -0.3287</td></tr><tr><td>Shore 00-20</td><td>6.4998</td><td>0.3427</td><td>0.4190</td><td>0.0100</td><td>0.0800, -0.6707</td></tr></table>

### Variant B: HTML table with MathML formulas

{case2_html_mathml}

### Variant C: HTML table with KaTeX formulas and CSS

{case2_html_katex}

### Variant D: Current repair strategy

| Left out |  |  | Strain energy function $\\hat{{\\Psi}}^{{\\mathrm{{KAN}}}} = a[(b\\bar{{s}}+1)^2 + c\\cosh(d I_1 + e) + f]^3$ |  |  |
| --- | --- | --- | --- | --- | --- |
|  | $a$ [MPa] | $b$ [-] | $c$ [-] | $d$ [-] | $e$, $f$ [-] |
| Shore 00-10 | 9.6046 | 0.3722 | 0.2392 | 0.0092 | 0.0805, -0.3287 |
| Shore 00-20 | 6.4998 | 0.3427 | 0.4190 | 0.0100 | 0.0800, -0.6707 |

### Variant E: Old expanded approximation with empty placeholders

| Left out | Strain energy function $\\hat{{\\Psi}}^{{\\mathrm{{KAN}}}} = a[(b\\bar{{s}}+1)^2 + c\\cosh(d I_1 + e) + f]^3$ |  |  |  |  |
| --- | --- | --- | --- | --- | --- |
|  | $a$ [MPa] | $b$ [-] | $c$ [-] | $d$ [-] | $e$, $f$ [-] |
| Shore 00-10 | 9.6046 | 0.3722 | 0.2392 | 0.0092 | 0.0805, -0.3287 |
| Shore 00-20 | 6.4998 | 0.3427 | 0.4190 | 0.0100 | 0.0800, -0.6707 |

### Variant F: Earlier fallback block

Table (repaired from HTML)

Column map:
- c1 = Left out
- c2-c6 = Strain energy function $\\hat{{\\Psi}}^{{\\mathrm{{KAN}}}} = a[(b\\bar{{s}}+1)^2 + c\\cosh(d I_1 + e) + f]^3$

- row 1: c1 = Left out ; c2 = $a$ [MPa] ; c3 = $b$ [-] ; c4 = $c$ [-] ; c5 = $d$ [-] ; c6 = $e$, $f$ [-]
- row 2: c1 = Shore 00-10 ; c2 = 9.6046 ; c3 = 0.3722 ; c4 = 0.2392 ; c5 = 0.0092 ; c6 = 0.0805, -0.3287
- row 3: c1 = Shore 00-20 ; c2 = 6.4998 ; c3 = 0.3427 ; c4 = 0.4190 ; c5 = 0.0100 ; c6 = 0.0800, -0.6707
"""


def main() -> int:
    experiment_root = Path(__file__).resolve().parent
    results_root = experiment_root / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    output_path = results_root / "render_probe.md"
    output_path.write_text(build_probe_markdown(), encoding="utf-8")
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
