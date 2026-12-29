# CubeGuide Dataset

This directory contains versioned, curated image datasets for CubeGuide computer-vision development.

## Dataset policy

- Keep original captures immutable. Do not crop, resize, recolour, sharpen, or overwrite raw images.
- Store capture metadata and annotations separately from image bytes.
- Do not commit generated benchmark outputs, temporary crops, screenshots, or personal/private imagery unrelated to the cube.
- Keep train/validation/test splits grouped by capture session and physical setup to avoid near-duplicate leakage.
- Every accepted image must have a stable ID, source/capture metadata, and a review status.
- Do not treat multiple views of the same cube in one session as independent subjects.

## Initial dataset plan

| ID | Category | Purpose | Initial target |
|---|---|---|---:|
| D01 | Frontal baseline | Six cube face colours, near-frontal views | 30–50 |
| D02 | Perspective | Yaw, pitch, roll and oblique views | 60–100 |
| D03 | Distance | Near, medium and far | 30–50 |
| D04 | Lighting | Bright, dim, warm, backlit, shadows | 50–80 |
| D05 | Orientation | Different cube orientations / visible face combinations | 40–60 |
| D06 | Occlusion | Partial hand and object occlusion | 30–50 |
| D07 | Background | Different surfaces and clutter | 30–50 |
| D08 | Motion blur | Mild motion and focus blur | 20–30 |
| D09 | Difficult negatives | Non-cube rectangles, grids and lookalikes | 50–100 |
| D10 | Video | Webcam sequences for tracking and guidance | 10–20 clips |

Targets are planning estimates, not acceptance quotas. Expand based on held-out evaluation and error analysis.

## D01 — Frontal baseline — Capture 001

Six phone photographs were reviewed as a first controlled baseline:
- red face
- yellow face
- orange face
- white face
- blue face
- green face

Review outcome: accepted for baseline experiments, with known limitations (single physical cube, one capture environment, similar camera distance and lighting). These images must not be used as evidence of generalisation.

**Pending:** copy the six original, unmodified image files into `datasets/raw/D01-frontal/capture-001/` and record their original filenames, dimensions, hashes, and capture metadata in a manifest. Do not substitute screenshots, montage images, or generated illustrations.

## D02 / D01 variants — Capture 002 (phone, office desk)

Eight uploaded originals were visually reviewed and registered in [`manifests/p1-capture-002.json`](manifests/p1-capture-002.json): four accepted primary three-face perspective views (D02) and four accepted secondary single-face framing/background variants (D01 variants). This is one physical cube and one capture session; keep all eight together for any train/validation/test split. Review is for dataset suitability only; sticker/corner annotations have not been created.

**Raw files pending:** the manifest records original filenames, dimensions, SHA-256 hashes, and review notes. The original image bytes have not yet been copied into this branch. Do not use a contact sheet or re-encoded substitute as the raw dataset.

## Recommended structure

```text
datasets/
  README.md
  raw/
    D01-frontal/
      capture-001/
  manifests/
    d01-capture-001.json
  annotations/
  splits/
```

The raw image directory is intended for the six original accepted captures. Keep annotations separate so image bytes remain immutable.
