# CubeGuide Phase 0 — Architecture Overview

This document describes the module boundaries, responsibilities, and planned data flow established in Task 0.1.

## Design Principles

- **Browser-first & client-side:** Everything runs in standard browser TypeScript via Vite with zero backend or ML runtime dependencies.
- **Strict contracts at boundaries:** Shared types (`src/core/types.ts`) are paired with runtime validators (`src/core/validation.ts`) because TypeScript types are erased at runtime.
- **Independent testability:** E1 (detection and tracking) and E2 (colour recognition) communicate through explicit data contracts (`Quad`, `ColorSample`, `ColorClassificationResult`) rather than hidden mutable state.
- **Evidence before abstraction:** No UI framework (e.g., React) or CV library (e.g., OpenCV.js) is added until Phase 0 measurements demonstrate a concrete need.

## Implemented vs. Planned

| Component | Path | Status in Task 0.1 | Responsibility |
| --- | --- | --- | --- |
| Core contracts | `src/core/types.ts` | **Implemented** | Shared immutable types: `Point2D`, `Quad`, `DetectionResult`, `TrackingResult`, `RGBColor`, `CIELabColor`, `ColorSample`, `ColorClassificationResult`, `ExperimentSummary`. |
| Runtime validators | `src/core/validation.ts` | **Implemented** | Side-effect-free validation helpers returning `ValidationResult<T>` for coordinates, quads (4 corners), confidence `[0, 1]`, timestamps, sticker indices `0..8`, RGB `[0, 255]`, CIELAB bounds, and composite results. |
| Experiment registry | `src/core/experiments.ts` | **Implemented** | Typed dashboard metadata reflecting current `Not started.` status for E1 and E2. |
| Dashboard UI | `src/main.ts`, `src/styles.css` | **Implemented** | Minimal vanilla TypeScript engineering dashboard for Phase 0. |
| Detection boundary | `src/vision/detection/index.ts` | **Contract only** (planned implementation) | `ImageFrame` and `FaceDetector` interface for single-frame cube-face detection (E1). |
| Geometry boundary | `src/vision/geometry/index.ts` | **Contract only** (planned implementation) | `QuadGeometry` interface for corner ordering, convexity, perspective projection, and 3×3 sticker region derivation. |
| Tracking boundary | `src/vision/tracking/index.ts` | **Contract only** (planned implementation) | `FaceTracker` interface for cross-frame smoothing, loss handling, and reacquisition (E1). |
| Colour boundary | `src/vision/colour/index.ts` | **Contract only** (planned implementation) | `ColourCalibrationProfile` and `StickerColorClassifier` interface for robust sampling, CIELAB classification, and confidence reporting (E2). |

## Planned Phase 0 Data Flow

```text
Fixture Image / Video Frame
           │
           ▼
   ImageFrame (RGBA bytes)
           │
           ▼
   src/vision/detection   ──► DetectionResult (quad, confidence, status, timestampMs)
           │
           ▼
   src/vision/tracking    ──► TrackingResult (stabilized quad, tracking state)
           │
           ▼
   src/vision/geometry    ──► 9 Sticker sampling regions (Quad[0..8], inset from borders)
           │
           ▼
   src/vision/colour      ──► ColorSample (RGB / CIELAB) ──► ColorClassificationResult
           │
           ▼
   Experiment Harness / Log (metrics, confusion matrix, failure review)
```

## Key Technical Decisions

1. **Corner order convention:** `Quad` is a readonly 4-tuple `[topLeft, topRight, bottomRight, bottomLeft]`. Using a tuple enforces length 4 at compile time, while `validateQuad` enforces it at runtime.
2. **Fractional RGB values allowed:** `isValidRGBChannel` accepts finite numbers in `[0, 255]`, not only integers, because robust statistics like the median of an even number of pixels can produce `.5` values.
3. **Discriminated `ValidationResult<T>`:** Validators return `{ ok: true, value }` or `{ ok: false, errors }` instead of throwing exceptions on untrusted fixture or frame data.
4. **No DOM globals in `src/core/`:** `ImageFrame` uses plain dimensions and `Uint8ClampedArray` so core contracts and vision algorithms remain runnable under Node-based Vitest tests.
5. **Safe DOM rendering:** `src/main.ts` builds nodes with `document.createElement` and `textContent` rather than raw HTML string interpolation.

## Phase 0 Geometry & Runtime Decisions (Post-P0.2 Review)

- **First guided scanning mode:** Fixed alignment-box scanning.
- **E1 live geometry candidates (to benchmark — no winner assumed):**
  - Primary candidate: **sticker-centre lattice fitting** (detecting sticker candidates and fitting a 3×3 projective grid to their centres).
  - Competing candidate: **outer quadrilateral detection** (outer face contour + polygon approximation).
- **Terminology:** **Homography** is the $3\times 3$ planar projective transformation matrix between unit face space $[0,1]^2$ and image space. **Perspective rectification** is resampling a tilted face into a flat square image via the inverse homography; direct sampling instead projects unit coordinates into the raw frame using the forward homography.
- **Colour labels:** Remain **provisional** until 6-centre calibration and full 54-sticker cube reconstruction.
- **OpenCV.js:** Benchmark/reference option only, not an approved production dependency.
- **Deferred:** Optical flow and learned keypoints/ML detectors.
