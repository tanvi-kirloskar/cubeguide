# D01 — Frontal calibration capture 003

This capture set contains 18 original JPEGs: six cube face-colour classes with three capture conditions per class. It was used only for the exploratory E2-CAL-003 centre-colour calibration experiment.

## Privacy and storage

The original photographs are **not committed to this repository**. The repository is public, and CubeGuide's `local-data/` directory is intentionally ignored by Git.

Place the original files at:

```text
local-data/
└── D01-frontal-calibration/
    └── capture-003/
        ├── blue-grey_board_close.jpg
        ├── ...
```

The full filename list, image dimensions, capture conditions and SHA-256 digests are recorded in `datasets/manifests/d01-frontal-calibration-capture-003.json`. The analysis script checks every digest before sampling.

## Capture limitations

- One physical cube, one capture session and one environment.
- Three images per colour are correlated, not independent subjects.
- No camera model, exposure, white balance or exact distances were recorded.
- Only a small centre ROI is sampled as a proxy for a centre sticker.
- No face detection, perspective rectification, all-nine-sticker sampling or 54-sticker reconstruction is evaluated.

The dataset is therefore a small exploratory baseline, not a production benchmark.
