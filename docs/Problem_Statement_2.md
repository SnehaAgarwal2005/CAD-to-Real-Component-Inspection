# Problem Statement 2 — Proposed Position and Dimensional Verification

## Objective
Extend the inspection prototype to verify component presence, position and dimensions against CAD specifications and engineering tolerances.

## Architecture
```mermaid
flowchart TD
 A[Real photograph] --> D[Calibration and pose estimation]
 B[CAD geometry] --> E[CAD projection]
 C[Stencil mask and JSON] --> G[Component mapping]
 D --> F[Image registration]
 E --> F
 F --> G
 G --> H[Presence verification]
 G --> I[Position verification]
 G --> J[Dimension verification]
 H --> K[Tolerance evaluation]
 I --> K
 J --> K
 K --> L[Inspection report]
```

## Methodology
1. Calibrate camera intrinsics and distortion using a calibration target; estimate pose relative to the assembly.
2. Project CAD geometry into the calibrated image and refine alignment with robust feature matching and registration.
3. Map expected component regions using stencil IDs and metadata.
4. Verify presence using appearance and structural evidence, retaining uncertain results for manual review.
5. Locate actual component landmarks independently of the expected mask. Compare observed and projected positions. Pixel displacement is sqrt((xr-xc)^2+(yr-yc)^2).
6. Measure dimensions using calibrated planar geometry where applicable, or depth/multiple views for nonplanar geometry. Compare measurements to nominal CAD dimensions in consistent units. Percentage error = 100 * abs(measured - nominal) / nominal.
7. Apply component-specific engineering tolerances and measurement uncertainty. Report pass, fail or uncertain, with measured deviations and visual evidence.

## Validation and limitations
Use known-good and deliberately defective assemblies, repeated captures, independent ground truth and held-out test cases. Evaluate detection precision/recall, position error and dimensional measurement error. Occlusion, reflections and calibration errors can reduce reliability. A single uncalibrated photograph cannot establish general 3D dimensions. This architecture is a proposed extension, not a claim of implemented metrology.
