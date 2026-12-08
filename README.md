# VizExperts Assignment — CAD-to-Real Component Inspection

## Objective
Identify missing or modified industrial assembly components using photographs, CAD renders, stencil masks and JSON component metadata.

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Execution
From the project root, run the existing reference-based inspection script in `src/`, then run:
```powershell
python .\src\inspect_cad.py
```
Keep the supplied dataset directory structure unchanged.

## Methodology
The reference-based pipeline uses image registration and component-level structural and edge differences. The CAD-to-real pipeline extracts stencil regions, isolates connected components and evaluates local contrast, texture, edge density and highlights. The experimental presence score uses thresholds of 0.60 for presence and 0.50 for absence, with a negative contrast condition for absence.

## Observed results
| Image | Significant change candidates (stencil IDs) |
|---|---|
| Reference | None |
| Test Image 1 | 10, 24 |
| Test Image 2 | 10, 24 |
| Test Image 3 | 25 |

TestCase2: 32 mapped components; 4 present, 2 absent, 16 uncertain, 10 not visible. Front bolts 28 and 29 were classified present; 30 and 31 absent, consistent with visual inspection.

## Outputs
- `outputs/inspection/`: reference-based reports and annotated images.
- `outputs/cad_inspection/`: CSV, JSON, annotated CAD and real images, and final comparison.
- `docs/Problem_Statement_2.md`: proposed position and dimension verification architecture.

## Limitations
Thresholds were tuned on the supplied examples; independent validation is needed. Reference-based change detection does not distinguish missing from modified parts reliably. Non-bolt parts and insufficient evidence remain uncertain. Not visible means no corresponding stencil region, not physical absence. CAD-to-real alignment and lighting affect results. Physical dimensional verification is proposed, not implemented.

## Author
Sneha Agarwal — VIT Bhopal University
