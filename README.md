# CubeGuide

CubeGuide is a browser-based 3×3 Rubik's Cube tutor. The product is being built around a guided physical-cube workflow: scan the six faces, reconstruct and validate the cube state, solve it, then guide and verify each physical move.

## Current application milestone

**Guided camera scan prototype** — branch: `feature/app-shell-live-camera`

The current browser app provides:
- A live camera preview using the browser's `getUserMedia` API.
- Guided selection of six named faces (front, right, back, left, up, down).
- In-session still-frame capture and scan progress.
- Retake/reset controls and camera permission/error handling.
- Responsive desktop and mobile layouts.

**Important limitation:** this is a capture/UI milestone, not an automatic cube scanner. The six face labels are selected by the user; frames are not yet analysed for cube geometry or sticker colours. Captures remain in page memory and are not uploaded or persisted. No cube-state reconstruction, solver, AR move guidance, or move verification is connected yet.

## Technical foundation

- **Vite + TypeScript (strict mode)** — browser application foundation.
- **Classical computer vision experiments** — pure TypeScript image processing, geometric candidate generation, evaluation harnesses and unit tests under `src/vision` and `experiments/e1-detection`.
- **Vitest + ESLint** — automated unit tests and linting.
- No backend or database is required for the current browser-first milestone.

## Run locally

On Windows PowerShell:

```powershell
npm.cmd install
npm.cmd run dev
```

Open the local URL printed by Vite. Camera access requires localhost or a secure HTTPS context and browser permission.

## Quality checks

```powershell
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run test
npm.cmd run build
```

## Repository areas

- `src/app/` — browser camera session lifecycle.
- `src/product-app.ts` — guided scan application UI and in-session capture flow.
- `src/vision/` — detection, geometry, colour and tracking foundations.
- `experiments/e1-detection/` — detection candidate experiments, protocols and evaluation.
- `experiments/e2_colour/` — colour calibration experiment code and reports.
- `docs/phase-0/` — original feasibility specification, architecture and experiment records.
- `local-data/` — private local capture data; ignored by Git and never to be committed.

## Current limitations and next milestones

1. Validate the camera scan UI on the local browser and real camera.
2. Connect captured frames to a measured, perspective-tolerant cube-face detector.
3. Add per-sticker colour sampling and calibrated classification.
4. Reconstruct and validate a legal 3×3 cube state.
5. Integrate a solver and replay-check its solution.
6. Build the teaching flow: 3D/AR move instructions, physical move verification and recovery.

Experimental detection results must not be presented as production accuracy until independently validated on suitable real-cube data.
