# E2 Centre-Colour Calibration — Capture 003

This is an offline, dependency-isolated feasibility experiment. It does not add OpenCV or Python to the browser application runtime.

## Dataset privacy and setup

The original 18 JPEGs are intentionally **not tracked in Git**. Keep the supplied originals locally at:

`local-data/D01-frontal-calibration/capture-003/`

The manifest at `datasets/manifests/d01-frontal-calibration-capture-003.json` records each filename and SHA-256 digest. Verify the local originals against those hashes before running the experiment.

## Method

1. Read the 18 originals listed in the manifest.
2. Take a fixed ROI centred in the image, sized to 3.5% of frame width × 3.5% of frame height (minimum 16 px per dimension).
3. Compute median RGB in the ROI and convert the median to CIELAB using OpenCV's D65 conversion.
4. Run leave-one-image-out nearest-class-centroid classification in CIELAB using Euclidean Delta E 76. Each held-out image is compared with the mean Lab prototype of the other two images of each colour.
5. Write JSON and CSV measurements under `reports/`.

## Run

From the repository root:

```powershell
python -m pip install -r experiments/e2_colour/calibration/requirements.txt
python experiments/e2_colour/calibration/analyse_capture.py
python -m unittest discover -s experiments/e2_colour/calibration/tests -v
```

## Interpretation

The result is a centre-sticker proxy only. The fixed centre ROI assumes the face is approximately centred. The 18 samples come from one physical cube and one capture session; leave-one-image-out is not independent-subject validation. The result does not establish full-sticker accuracy, full-cube reconstruction accuracy, or readiness for a live camera classifier.
