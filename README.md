# CubeGuide

CubeGuide is a browser-based 3×3 Rubik's Cube solving assistant built incrementally from first principles.

The eventual application will capture a live camera feed, detect physical cube faces, classify the nine stickers per face, validate and reconstruct the digital cube state, compute a solving sequence, render an interactive 3D simulation, overlay AR move guidance, and verify physical moves while handling tracking loss.

## Current Phase

**Phase 0 — Technical Feasibility & De-risking** (branch: `phase-0/de-risking`)

Because a physical cube is not yet available, initial experiments rely on recorded images, public datasets, and synthetic fixtures.

Main feasibility spikes:

- **E1 — Cube Detection & Tracking** (`Status: Not started.`)
- **E2 — Sticker Colour Recognition** (`Status: Not started.`)

No accuracy, tracking, or dataset completion claims are made yet.

## Tech Stack (Task 0.1 Foundation)

- **Vite** — local development server and production bundler
- **TypeScript (strict mode)** — static typing for contracts and future vision modules
- **Vanilla TypeScript** — lightweight Phase 0 dashboard with no UI framework yet
- **Vitest** — unit testing
- **ESLint** — flat-config linting

No backend, database, cloud services, YOLO, PyTorch, TensorFlow, or OpenCV.js are installed in this phase.

## Getting Started

On Windows PowerShell, use `npm.cmd` because the PowerShell `npm` script wrapper is blocked by execution policy.

```powershell
npm.cmd install
npm.cmd run dev
```

Open the local URL printed by Vite to view the CubeGuide Computer Vision Feasibility Lab dashboard.

## Scripts

| Command | Purpose |
| --- | --- |
| `npm.cmd run dev` | Start the Vite development server |
| `npm.cmd run build` | Build the production bundle into `dist/` |
| `npm.cmd run typecheck` | Run strict TypeScript checking (`tsc --noEmit`) |
| `npm.cmd run test` | Execute Vitest unit tests (`vitest run`) |
| `npm.cmd run lint` | Lint source, test, and config files with ESLint |

## Project Structure

```text
cubeguide/
├── docs/phase-0/          # Specification, experiment log, dataset register, architecture
├── experiments/           # E1 and E2 experiment workspace guides
├── public/fixtures/       # Browser-served fixtures (none downloaded yet)
├── src/
│   ├── core/              # Shared TypeScript contracts, validators, experiment metadata
│   ├── vision/            # Interface boundaries for detection, geometry, colour, tracking
│   ├── main.ts            # Feasibility Lab dashboard entry point
│   └── styles.css         # Engineering dashboard styles
└── tests/
    ├── unit/              # Unit tests for contracts and validation helpers
    └── fixtures/          # Test fixture documentation
```

## Documentation

- [Phase 0 Specification](docs/phase-0/README.md) — preserved original de-risking specification
- [Architecture Overview](docs/phase-0/architecture.md) — module responsibilities and planned data flow
- [Experiment Log](docs/phase-0/experiment-log.md) — methodology and results template
- [Dataset Register](docs/phase-0/dataset-register.md) — dataset provenance, licences, and limitations
