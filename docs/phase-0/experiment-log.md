# Phase 0 — Experiment Log

This document records reproducible methodology, conditions, configurations, metrics, failures, and decisions for **E1 (Cube Detection & Tracking)** and **E2 (Sticker Colour Recognition)**.

> **Current status:** E2-CAL-003 has been executed as an exploratory centre-colour proxy experiment. E1 and production-readiness gates remain unachieved.

## Provisional Audit Gates

From [docs/phase-0/README.md](./README.md):

- **E1 (provisional, not achieved):** corner localization error < 10% of sticker-cell width on >= 90% of steady frames, with near-zero confident false faces.
- **E2 (provisional, not achieved):** >= 98% per-sticker accuracy and 90% of scans requiring <= 2 manual corrections.

These criteria are targets to validate and refine once real datasets and fixtures are registered and tested.

## Methodology

For each run:

1. Register every input clip, image, or synthetic fixture in [dataset-register.md](./dataset-register.md) before logging metrics.
2. Freeze and record the algorithm version, parameter configuration, and commit SHA.
3. Evaluate E1 and E2 independently on clearly separated conditions (steady vs. motion blur, warm vs. cool vs. mixed lighting, synthetic vs. real-world).
4. Record failure examples alongside aggregate metrics; do not compare results across incompatible datasets as if equivalent.
5. Assign a decision (`pass`, `fail`, or `inconclusive`) strictly from measured evidence.

## Run Register

| Run ID | Experiment | Status | Date | Dataset / Fixture ID | Algorithm Version | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| — | E1 | Not started | — | — | — | — |
| E2-CAL-003 | E2 centre-colour calibration | Executed | 2026-12-29 | D01-frontal-calibration/capture-003 | Fixed centre ROI + CIELAB nearest centroid | Inconclusive for E2 readiness |

## Run Entry Template

Copy this section for each executed experiment run.

```markdown
### <RUN_ID> — <E1 | E2>: <Short Title>

- **Date:** YYYY-MM-DD
- **Operator:**
- **Git commit / branch:**
- **Browser / OS / Device / Camera:**
- **Resolution & frame rate:**
- **Lighting condition:**
- **Approximate camera-to-cube distance:**
- **Cube type & sticker finish:** (or "synthetic fixture")
- **Background & orientation:**
- **Dataset / fixture identifier(s):**
- **Algorithm version & parameters:**
- **Ground-truth source:**

#### Metrics

- (E1: detection success rate, normalized corner error, false-positive rate, tracking continuity/recovery, per-frame latency)
- (E2: per-sticker accuracy, per-face exact-match rate, full-cube exact-match rate, confusion matrix, manual corrections per scan)

#### Failure Examples & Screenshots

- Describe failure cases and link saved screenshots/logs.

#### Decision

- **Outcome:** pass | fail | inconclusive
- **Notes / next action:**
```


### E2-CAL-003 — E2: Six-centre colour calibration baseline

- **Date:** 2026-12-29
- **Dataset:** `D01-frontal-calibration / capture-003` (18 images; six colours; three conditions per colour)
- **Method:** Fixed 3.5% centre ROI, median RGB converted to CIELAB (D65), leave-one-image-out nearest class centroid using Delta E 76
- **Observed result:** 18/18 centre-proxy classifications correct (100.0%) on this small capture set
- **Decision:** **Inconclusive for E2 readiness.** This does not establish per-sticker, per-face, 54-sticker, independent-subject or live-camera accuracy.
- **Known limitation:** One physical cube and one capture session; red/orange showed the smallest runner-up separation and red the largest within-class spread.
- **Raw data:** Kept locally under ignored `local-data/`; only metadata, SHA-256 digests and aggregate results are tracked.
- **Next action:** Evaluate nine sticker-centre regions on annotated face quads across multiple sessions, devices and lighting conditions.

See [E2-CAL-003 report](../../experiments/e2_colour/calibration/reports/E2-CAL-003-report.md) for the detailed result and limitations.
