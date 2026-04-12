from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_probe_markdown() -> str:
    return """[TOC]

# Renderability Probe

This file compares identical table content across different markup styles in the
current preview environment.

## Case 1: Simple 3-column formula table

### Variant A: Original HTML table

<table><tr><td>Type</td><td>Deformation</td><td>Relevant experimental output</td></tr><tr><td>Uniaxial tension (UT)</td><td>$F = [\\lambda\\ 0\\ 0;\\ 0\\ 1/\\sqrt{\\lambda}\\ 0;\\ 0\\ 0\\ 1/\\sqrt{\\lambda}]$</td><td>$\\sigma_1 = -\\lambda_2 \\frac{\\partial \\psi}{\\partial \\lambda_2} + \\lambda_1 \\frac{\\partial \\psi}{\\partial \\lambda_1}$</td></tr><tr><td>Equibiaxial tension (ET)</td><td>$F = [\\lambda\\ 0\\ 0;\\ 0\\ \\lambda\\ 0;\\ 0\\ 0\\ 1/\\lambda^2]$</td><td>$\\sigma_1 = \\sigma_2 = -\\lambda_3 \\frac{\\partial \\psi}{\\partial \\lambda_3} + \\lambda_1 \\frac{\\partial \\psi}{\\partial \\lambda_1}$</td></tr><tr><td>Pure shear stress (PS)</td><td>$F = [\\lambda\\ 0\\ 0;\\ 0\\ 1\\ 0;\\ 0\\ 0\\ 1/\\lambda]$</td><td>$\\sigma_1 = -\\lambda_3 \\frac{\\partial \\psi}{\\partial \\lambda_3} + \\lambda_1 \\frac{\\partial \\psi}{\\partial \\lambda_1}$; $\\sigma_2 = -\\lambda_3 \\frac{\\partial \\psi}{\\partial \\lambda_3} + \\lambda_2 \\frac{\\partial \\psi}{\\partial \\lambda_2}$</td></tr></table>

### Variant B: Markdown pipe table

| Type | Deformation | Relevant experimental output |
| --- | --- | --- |
| Uniaxial tension (UT) | $F = [\\lambda\\ 0\\ 0;\\ 0\\ 1/\\sqrt{\\lambda}\\ 0;\\ 0\\ 0\\ 1/\\sqrt{\\lambda}]$ | $\\sigma_1 = -\\lambda_2 \\frac{\\partial \\psi}{\\partial \\lambda_2} + \\lambda_1 \\frac{\\partial \\psi}{\\partial \\lambda_1}$ |
| Equibiaxial tension (ET) | $F = [\\lambda\\ 0\\ 0;\\ 0\\ \\lambda\\ 0;\\ 0\\ 0\\ 1/\\lambda^2]$ | $\\sigma_1 = \\sigma_2 = -\\lambda_3 \\frac{\\partial \\psi}{\\partial \\lambda_3} + \\lambda_1 \\frac{\\partial \\psi}{\\partial \\lambda_1}$ |
| Pure shear stress (PS) | $F = [\\lambda\\ 0\\ 0;\\ 0\\ 1\\ 0;\\ 0\\ 0\\ 1/\\lambda]$ | $\\sigma_1 = -\\lambda_3 \\frac{\\partial \\psi}{\\partial \\lambda_3} + \\lambda_1 \\frac{\\partial \\psi}{\\partial \\lambda_1}$ ; $\\sigma_2 = -\\lambda_3 \\frac{\\partial \\psi}{\\partial \\lambda_3} + \\lambda_2 \\frac{\\partial \\psi}{\\partial \\lambda_2}$ |

## Case 2: Merged-header parameter table

### Variant A: Original HTML table

<table><tr><td rowspan="2">Left out</td><td colspan="5">Strain energy function $\\hat{\\Psi}^{\\mathrm{KAN}} = a[(b\\bar{s}+1)^2 + c\\cosh(d I_1 + e) + f]^3$</td></tr><tr><td>$a$ [MPa]</td><td>$b$ [-]</td><td>$c$ [-]</td><td>$d$ [-]</td><td>$e$, $f$ [-]</td></tr><tr><td>Shore 00-10</td><td>9.6046</td><td>0.3722</td><td>0.2392</td><td>0.0092</td><td>0.0805, -0.3287</td></tr><tr><td>Shore 00-20</td><td>6.4998</td><td>0.3427</td><td>0.4190</td><td>0.0100</td><td>0.0800, -0.6707</td></tr></table>

### Variant B: Current repair strategy

| Left out |  |  | Strain energy function $\\hat{\\Psi}^{\\mathrm{KAN}} = a[(b\\bar{s}+1)^2 + c\\cosh(d I_1 + e) + f]^3$ |  |  |
| --- | --- | --- | --- | --- | --- |
|  | $a$ [MPa] | $b$ [-] | $c$ [-] | $d$ [-] | $e$, $f$ [-] |
| Shore 00-10 | 9.6046 | 0.3722 | 0.2392 | 0.0092 | 0.0805, -0.3287 |
| Shore 00-20 | 6.4998 | 0.3427 | 0.4190 | 0.0100 | 0.0800, -0.6707 |

### Variant C: Old expanded approximation with empty placeholders

| Left out | Strain energy function $\\hat{\\Psi}^{\\mathrm{KAN}} = a[(b\\bar{s}+1)^2 + c\\cosh(d I_1 + e) + f]^3$ |  |  |  |  |
| --- | --- | --- | --- | --- | --- |
|  | $a$ [MPa] | $b$ [-] | $c$ [-] | $d$ [-] | $e$, $f$ [-] |
| Shore 00-10 | 9.6046 | 0.3722 | 0.2392 | 0.0092 | 0.0805, -0.3287 |
| Shore 00-20 | 6.4998 | 0.3427 | 0.4190 | 0.0100 | 0.0800, -0.6707 |

### Variant D: Earlier fallback block

Table (repaired from HTML)

Column map:
- c1 = Left out
- c2-c6 = Strain energy function $\\hat{\\Psi}^{\\mathrm{KAN}} = a[(b\\bar{s}+1)^2 + c\\cosh(d I_1 + e) + f]^3$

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
