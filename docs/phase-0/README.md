# Phase 0 — De-risking CubeGuide

## Aim

Validate the two highest-risk parts of the CubeGuide MVP before committing to the full implementation:

- **E1 — Live cube detection and tracking:** determine whether a browser-based classical computer-vision pipeline can detect the cube face, estimate its four corners, and keep the face geometry stable across frames.
- **E2 — Sticker colour recognition:** determine whether calibrated colour sampling can classify the nine stickers on a visible face reliably across lighting conditions.

This phase is an evidence-gathering phase, not a feature-completion phase. Do not claim real-world tracking or colour accuracy until measured on recorded and live camera footage.

## Constraints

- Browser-first, client-side architecture.
- TypeScript is the default implementation language.
- No backend, database, accounts, paid cloud services, or deep-learning model in this phase.
- Keep E1 and E2 independently testable.
- Record datasets, environment, parameters, failures, and measurements so results can be reproduced.

## E1 — Detection and tracking spike

### Questions

1. Can we detect a cube face under controlled camera positioning?
2. Can we estimate its four corners consistently?
3. Can we track those corners over consecutive frames?
4. What happens under rotation, motion blur, hand occlusion, and changing distance?
5. Is a fixed alignment guide sufficient for the first MVP, or is automatic detection viable?

### Candidate baseline

Start with classical image processing and geometric checks. Evaluate contour/quad detection and a 3x3 grid fit. Do not introduce OpenCV.js unless the browser-native/TypeScript spike demonstrates a concrete need.

### Measurements

- Detection success rate on steady frames.
- Corner localization error, normalized by sticker-cell width.
- False-positive rate (confident detection when the cube is not correctly detected).
- Tracking continuity and recovery after brief occlusion.
- Processing latency per frame.

### Audit-derived provisional gate

The independent audit proposes corner error below 10% of a cell in at least 90% of steady frames, with near-zero confident false faces. Treat this as a provisional engineering gate to validate and refine, not as an already achieved result.

## E2 — Colour recognition spike

### Questions

1. Can we sample sticker colours without including borders, glare, or neighbouring stickers?
2. Does calibration from the six centre stickers improve classification?
3. How robust is CIELAB distance-based classification under warm, cool, mixed, and uneven lighting?
4. Can global assignment enforce exactly eight non-centre stickers per colour?
5. How often would a user need to correct a sticker manually?

### Candidate baseline

- Sample a central region of each sticker and use a robust statistic such as the median.
- Calibrate references from the six face centres.
- Evaluate in CIELAB rather than relying only on fixed HSV thresholds.
- After all six faces are scanned, evaluate global assignment with eight non-centre stickers per colour.
- Preserve confidence and allow manual correction; never silently force a low-confidence result.

### Measurements

- Per-sticker classification accuracy.
- Per-face exact-match rate.
- Full-cube exact-match rate when a complete labelled scan is available.
- Confusion matrix, especially red/orange and white/yellow.
- Number of manual corrections per scan.

### Audit-derived provisional gate

The independent audit proposes at least 98% sticker accuracy and 90% of scans requiring no more than two manual clicks. Validate these thresholds against a clearly documented dataset and device/lighting matrix.

## Experiment protocol

For each experiment, record:

- Date, browser, operating system, device and camera.
- Camera resolution and frame rate.
- Lighting condition and approximate camera-to-cube distance.
- Cube type, sticker finish, background and orientation.
- Input clip or fixture identifier.
- Algorithm version and configuration.
- Ground-truth labels/coordinates.
- Metrics, failures and representative screenshots.
- Decision: pass, fail, or inconclusive.

Do not compare results from different datasets or conditions as if they were equivalent.

## Deliverables

1. Reproducible E1 detection/tracking spike.
2. Reproducible E2 colour-classification spike.
3. Small labelled fixture set and experiment log.
4. Results report with metrics and failure examples.
5. Go/no-go decision and documented fallback.

## Exit criteria

Phase 0 is complete only when:

- E1 and E2 have been tested against recorded fixtures and documented conditions.
- The measured results are reproducible.
- Failure cases and limitations are documented.
- The team chooses a supported camera approach and colour pipeline, or explicitly selects a constrained fallback (for example, guided fixed alignment).
- Architecture decisions are recorded before the main product implementation begins.

## References

- CubeGuide Independent Engineering Audit, 17 December 2026, especially pp. 2, 5–7 and the phased roadmap on p. 12.
- Audit experiment gates E1/E2 are provisional criteria; actual pass/fail status must come from CubeGuide measurements.
