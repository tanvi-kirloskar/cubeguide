# E2-CAL-003 — Six-centre colour calibration baseline

- **Date:** 2026-12-29
- **Dataset:** `D01-frontal-calibration / capture-003`
- **Input:** 18 original JPEGs; 6 colour classes; 3 capture conditions per class
- **Method:** Fixed centre ROI median RGB → CIELAB (D65) → leave-one-image-out nearest class centroid (Delta E 76)
- **ROI:** 3.5% of frame width × 3.5% of frame height, centred; minimum 16 px per dimension
- **Implementation:** `analyse_capture.py`

## Result

**18/18 correct (100.0%)** in leave-one-image-out centre-proxy classification.

| Colour | Samples | Correct | Mean nearest-centroid ΔE76 |
|---|---:|---:|---:|
| Blue | 3 | 3 | 2.05 |
| Green | 3 | 3 | 3.75 |
| Orange | 3 | 3 | 3.63 |
| Red | 3 | 3 | 9.41 |
| White | 3 | 3 | 6.35 |
| Yellow | 3 | 3 | 4.02 |

The smallest observed runner-up margin is between red and orange. The red samples have the largest within-class spread in this small capture set, which is a useful warning for the next experiment.

## Decision

**Inconclusive for E2 readiness; positive for proceeding to a controlled next experiment.** The observed 18/18 result shows that the six centre-colour classes are separable in these images under the chosen fixed centre ROI. It does not validate the actual sticker-sampling pipeline or a live camera system.

## Limitations

- One physical cube, one capture session, one environment.
- Three images per class are highly correlated and are not independent subjects.
- The experiment samples one small central ROI per image, not nine stickers per face.
- No face detection, homography, perspective rectification, sticker-border exclusion, or glare/occlusion handling is evaluated.
- The 100% figure must not be described as production accuracy or 54-sticker accuracy.

## Next experiment

Use annotated face quads and nine sticker-centre regions from multiple capture sessions. Compare median inset sampling against centre-only sampling, then test red/orange and white/yellow under deliberately varied exposure and white balance. Keep the six-centre profile provisional until the full 54-sticker reconstruction constraints are exercised.

**Reproducibility note:** Raw images are excluded from Git and must be supplied locally under `local-data/D01-frontal-calibration/capture-003/`. The manifest contains SHA-256 digests for integrity verification.
