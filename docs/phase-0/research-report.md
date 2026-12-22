# CubeGuide — Phase 0 / Task 0.2: Open Source Research & Dataset Evaluation

- **Date:** 2026-12-22
- **Branch / Base Commit:** `phase-0/de-risking` at `f626e44`
- **Status:** Reconciled following independent technical review (NotebookLM & Claude); awaiting final PM approval before E1 implementation.

> [!NOTE]
> **Evidence provenance convention used throughout this report:**
> - **[Source-verified]** — directly inspected in repository files or GitHub REST API responses on 2026-12-22.
> - **[README claim]** — stated in a repository's README without full code/data verification.
> - **[Paper claim]** — stated in cited academic literature.
> - **[Independent review — pending reproduction]** — reported by the NotebookLM/Claude review; **not** treated as independently reproduced here until checked directly.
> - **[Assumption]** — engineering judgment or hypothesis requiring experimental measurement.

---

## 1. Phase 0 Constraints & Geometry Decisions

From [README.md](./README.md) (preserved unchanged) and [architecture.md](./architecture.md):

- Browser-first, client-side TypeScript via Vite; no backend, database, accounts, paid cloud services, or deep-learning models in Phase 0.
- E1 (Detection & Tracking) and E2 (Colour Recognition) remain independently testable behind `src/core/types.ts` contracts.
- **Provisional gates (not yet achieved):**
  - E1: corner localization error < 10% of sticker-cell width on ≥ 90% of steady frames, near-zero confident false faces.
  - E2: ≥ 98% per-sticker accuracy, 90% of scans needing ≤ 2 manual corrections.

### Recorded Geometry & Runtime Decisions

1. **First guided scanning mode:** **Fixed alignment-box scanning** is the initial guided fallback/baseline mode (zero detection false positives, minimal compute).
2. **Primary candidate for live geometry (E1):** **Sticker-centre lattice fitting** (detecting sticker candidates and fitting a 3×3 projective grid to their centres).
3. **Competing candidate for live geometry (E1):** **Outer quadrilateral detection** (tracing the outer cube-face contour and approximating a 4-vertex polygon).
   - *Do not assume lattice fitting will outperform outer-quad detection.* Both must be benchmarked against the same fixtures and metrics.
4. **Terminology — Homography vs. Perspective Rectification:**
   - **Homography** is the $3\times 3$ planar projective transformation matrix mapping between unit face coordinates $[0,1]^2$ and image pixel coordinates $(x, y)$.
   - **Perspective rectification (warping)** is the *operation* of resampling a tilted face region into a flat square image using the inverse homography. Alternatively, the forward homography can **project sample coordinates directly** into the raw camera frame without allocating/resampling a warped image.
5. **Colour-label lifecycle:** Raw colour labels remain **provisional** during per-face scanning until **6-centre calibration** and **complete 54-sticker cube reconstruction** (with confidence preserved and ambiguity never silently hidden).
6. **OpenCV.js:** Treated strictly as a **benchmark/reference option**, *not* an approved production dependency.
7. **Deferred items:** **Optical flow** and **learned keypoints / ML detectors** remain deferred beyond Phase 0 baseline evaluation.

---

## 2. Original Five GitHub Repositories (Primary-Source Audit)

All five original repositories were reachable via the GitHub REST API on 2026-12-22.

| # | Repository | Primary Language / Last Push | Licence (SPDX) | Evidence Inspected |
| --- | --- | --- | --- | --- |
| 1 | [exactful/rubiks-cube-face-detection](https://github.com/exactful/rubiks-cube-face-detection) | Python (`2023-02-06`) | **None detected** (treat as unlicensed — no copying/redistribution) | Metadata, `README.md`, `requirements.txt`, `detect.py` |
| 2 | [Yoshi-tech/ChromaCube](https://github.com/Yoshi-tech/ChromaCube) | Python (`2026-01-15`) | **MIT** | Metadata, `README.md`, `src/app.py` |
| 3 | [CubeLabsNZ/CubeCV](https://github.com/CubeLabsNZ/CubeCV) | C++ (`2024-03-17`) | **None detected** (treat as unlicensed — no copying/redistribution) | Metadata, `readme.md`, top-level & submodule directory listings |
| 4 | [johntton/RubikSolver](https://github.com/johntton/RubikSolver) | C / C++17 (`2026-10-30`) | **GPL-2.0** (strong copyleft — do **not** copy code) | Metadata, `README.md`, `CMakeLists.txt`, `src/ColorDetector.cpp`, `src/CubeScanner.cpp` |
| 5 | [MahimanaGIT/Rubiks-Cube-Detector](https://github.com/MahimanaGIT/Rubiks-Cube-Detector) | Python (`2021-10-09`) | **None detected** (treat as unlicensed — no copying/redistribution) | Metadata, `README.md`, `Detect.py` (partial head inspected) |

### Detailed Comparison — Original Five

#### 1. `exactful/rubiks-cube-face-detection`
- **Detection & segmentation:** **[Source-verified]** Crops central 50% of 1280×720 frame → grayscale → `fastNlMeansDenoising` → `blur(3×3)` → `Canny(30, 60, 3)` → `dilate(9×9)` → `findContours(RETR_TREE)` → `approxPolyDP(0.1 × arcLength)`. Retains 4-sided contours (`w/h` ratio `0.8–1.2`, `w` `30–80 px`, `area >= 900`).
- **Static vs. live video:** **[Source-verified]** Live webcam (`cv.VideoCapture(0)`).
- **Perspective handling:** **[Source-verified]** None (uses axis-aligned `cv.boundingRect` and squarish `0.8–1.2` aspect filter; no homography).
- **Grid / sticker detection:** **[Source-verified]** Detects individual sticker contours; **[README claim]** validates 9 contours via spatial spread relative to centre contour.
- **Colour classification:** **[Source-verified]** `get_dominant_colour` (described as `KMeans (k=1)` in **[README claim]**) → BGR-to-Lab → `pyciede2000` ($\Delta E_{00}$) against static `config.BGR_COLOURS`. Lighting calibration is listed as TODO (**[README claim]**).
- **Temporal tracking:** None verified.
- **Dependencies & runtime:** **[Source-verified]** Python 3, `numpy==1.23.5`, `opencv-python==4.6.0.66`, `pyciede2000==0.0.21`.
- **Licence & reuse:** **[Source-verified]** No licence file detected — concepts only; do not copy code.
- **Limitations & relevance:** Rigid pixel-size thresholds break with scale/distance changes; `fastNlMeansDenoising` is expensive in browser JS (**[Assumption]**); no calibration or tracking; unlicensed.

#### 2. `Yoshi-tech/ChromaCube`
- **Detection & segmentation:** **[Source-verified]** None — fixed centered `200×200` pixel ROI on `640×480` feed.
- **Static vs. live video:** **[Source-verified]** Live webcam streamed as MJPEG via Flask.
- **Perspective handling:** **[Source-verified]** None.
- **Grid / sticker detection:** **[Source-verified]** Uniform 3×3 division of `200×200` ROI with no border inset shown in `get_sticker_colors`.
- **Colour classification:** **[Source-verified]** Per-cell `cv2.mean` BGR converted to HSV and classified via hardcoded thresholds (`bgr_to_color_name`), leaving Hue gaps (`86–89`, `131–169`) returning `"Unknown"`. No centre calibration.
- **Temporal tracking:** **[Source-verified]** 5-frame moving-average RGB smoothing buffer (`N = 5`) per cell (colour smoothing only, no geometric tracking).
- **Dependencies & runtime:** **[Source-verified]** Python 3, Flask, OpenCV, NumPy backend; minimal HTML/CSS/Fetch API frontend.
- **Licence & reuse:** **[Source-verified]** **MIT**.
- **Limitations & relevance:** Requires Python/Flask backend; fixed ROI + mean RGB + hardcoded HSV thresholds are fragile under glare, tilt, borders, and lighting shifts.

#### 3. `CubeLabsNZ/CubeCV`
- **Detection & segmentation:** **[README claim]** Hybrid 3-stage pipeline: `1-cube-segmentation` (Grounding DINO bbox → LangSAM segmentation), `2-piece-detection` (classical CV), `3-state-mapping`. Archived `v1-calhacks` used SwiftUI + C++ OpenCV (masking/thresholding, contours, connected components, Canny, RDP).
- **Static vs. live video:** **[README claim]** Designed for continuous video stream while rotating the cube.
- **Perspective / grid / colour / tracking:** **Unverified** — all three pipeline stages reside in external Git submodules not listed in the parent Contents API response. **[README claim]** Notes hand placements obscuring corners break line detection.
- **Dependencies & runtime:** **[Source-verified]** Parent language listed as C++; exact submodule manifests/dependencies unverified.
- **Licence & reuse:** **[Source-verified]** No licence file detected in parent repo (submodule licences unverified) — treat as unlicensed.
- **Limitations & relevance:** Heavy DL stack (DINO + LangSAM) violates Phase 0 no-DL / browser-first constraint. Useful mainly for documenting corner-occlusion failure mode.

#### 4. `johntton/RubikSolver`
- **Detection & segmentation:** **[Source-verified]** None — fixed centered `300×300` grid overlay (`CubeScanner.cpp`).
- **Static vs. live video:** **[Source-verified]** Live webcam via OpenCV (`cv::VideoCapture`).
- **Perspective handling:** **[Source-verified]** None.
- **Grid / sticker detection:** **[Source-verified]** Splits `300×300` ROI into 3×3 cells; `ColorDetector.cpp` applies `medianBlur(3)` and crops the **inner 50% (`25%..75%`)** of each cell to exclude borders.
- **Colour classification:** **[Source-verified]** Converts BGR to normalized CIELAB (`L/255, (a-128)/127, (b-128)/127`); **[README claim]** uses k-means-based classification across 6 scanned faces (remainder of `ColorDetector.cpp` beyond inspected head is truncated — exact k-means details unverified).
- **Temporal tracking:** None verified. **[Source-verified]** Includes **20-frame camera warmup followed by locking `CAP_PROP_AUTO_EXPOSURE` and `CAP_PROP_AUTO_WB`** so colours stay consistent across faces.
- **Dependencies & runtime:** **[Source-verified]** C++17, CMake ≥ 3.10, OpenCV 4.x (`core, imgproc, highgui, videoio, imgcodecs`), vendored C `muodov/kociemba`.
- **Licence & reuse:** **[Source-verified]** **`GPL-2.0`** (strong copyleft) — **do NOT copy code**.
- **Limitations & relevance:** Native C++ desktop app, GPL-2.0, fixed grid only. Concepts worth studying: inner-50% cell inset + median blur, and investigating browser `MediaStreamTrack` exposure/WB lock support during live-camera capture.

#### 5. `MahimanaGIT/Rubiks-Cube-Detector`
- **Detection & segmentation:** **[Source-verified head / README claim]** Grayscale → Canny → closed contours → quad approximation; `clean_squares` computes centroid and average slope of edge midpoints. **[README claim]** Supports 3×3×3 and 4×4×4 cubes.
- **Static vs. live video:** **[README claim]** Both images and video; **[Source-verified]** `Detect.py` opens `cv2.VideoCapture(0)` at `1080` width.
- **Perspective handling:** **[Source-verified]** Rough tilt slope calculation in `clean_squares`; full homography matrix unverified (below inspected head).
- **Grid / sticker detection:** **[README claim]** Nearest-neighbour extrapolation predicts occluded/undetected squares relative to overall centroid.
- **Colour classification:** **[Source-verified]** Hardcoded RGB `scipy.spatial.KDTree` nearest-neighbour matching against pure primary tuples (`red=(255,0,0)`, etc.) — **not** HSV or CIELAB.
- **Temporal tracking:** **[README claim]** Optical Flow motion tracking (exact implementation unverified — below inspected head).
- **Dependencies & runtime:** **[Source-verified]** Python, `cv2.cv2`, `numpy`, `imutils`, `scipy.spatial`.
- **Licence & reuse:** **[Source-verified]** No licence file detected — do not copy code.
- **Limitations & relevance:** Pure RGB `KDTree` matching is fragile under lighting drift; legacy `cv2.cv2` import; unlicensed; optical flow deferred.

---

## 3. Additional Research References

### A. Added from Independent Review

| # | Repository | Stack / Runtime | Licence | Evidence & Relevance |
| --- | --- | --- | --- | --- |
| 6 | [sebastienlato/cube-solver](https://github.com/sebastienlato/cube-solver) | TypeScript, Vite, React 18, Three.js (`@react-three/fiber`/`drei`), `cubejs`, Vitest, Playwright (**[Source-verified]** via `package.json`) | **None detected in GitHub API metadata** — **unresolved licence / reuse uncertainty** (do **not** copy code until clarified) | **[Source-verified README]** Browser-only 3×3 solver from **two opposite-corner photos** (3 faces each), animated 3D solution, offline/no-backend. Relevant as an architectural reference showing zero-OpenCV, zero-ML browser-side solving with Vitest/Playwright tooling. Internal vision/colour algorithms **not yet audited**. |

### B. Earlier Task 0.2 Search Discoveries (Retained)

*(Assessed via public search evidence and repository docs; source files not line-by-line audited here unless noted.)*

| # | Repository | Stack / Runtime | Licence | Detection / Tracking | Colour Classification | Browser Fit | Reuse Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | [thx2an/rubik-tutor](https://github.com/thx2an/rubik-tutor) | TS/JS, Canvas, Three.js | **MIT** | Browser guided scanning | **CIELAB + Hungarian (Munkres) constrained assignment** | **Very high** | Primary E2 reference & fixed-guide E1 fallback |
| 8 | [kkoomen/qbr](https://github.com/kkoomen/qbr) | Python 3, OpenCV | **MIT** | Classical contour/edge + grid sampling | **CIEDE2000 ($\Delta E_{00}$)** + calibration mode | Medium (algorithm ref) | Strong E1/E2 reference |
| 9 | [dwalton76/rubiks-cube-tracker](https://github.com/dwalton76/rubiks-cube-tracker) | Python, OpenCV | **MIT** | Classical localization & RGB extraction | Raw RGB JSON (decoupled from classification) | Medium (arch ref) | Good E1→E2 decoupling ref |
| 10 | [dwalton76/rubiks-color-resolver](https://github.com/dwalton76/rubiks-color-resolver) | Python | **MIT** | None (consumes RGB JSON; 2×2–7×7) | 3D RGB **TSP-based sorting/clustering** | Medium (comparator) | Optional E2 comparator |
| 11 | [JimWid/Rubiks_Cube_Solver](https://github.com/JimWid/Rubiks_Cube_Solver) | Next.js / TS, ONNX Runtime Web, Canvas | **GPL-3.0** | Fine-tuned **YOLO** `.onnx` in browser | Model-driven | Low for Phase 0 (DL + GPL-3.0) | Do not copy; post-Phase-0 fallback ref |

### Out-of-Scope Solver / Rendering References (Licence Awareness Only)
- `ldez/cubejs` — **MIT** (Kociemba two-phase solver in JS).
- `cubing/cubing.js` — **MPL-2.0** (twisty-puzzle state/3D library; file-level copyleft).

---

## 4. Side-by-Side Matrix (All 11 Evaluated Vision/Solver Repos)

| Repo | Live Video | Static Image | Homography / Rectification | Grid / Sticker Method | Colour Space / Classifier | Temporal Tracking | Client-Side Browser? | Licence Safe for Reuse? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exactful/rubiks-cube-face-detection` | Yes | Adaptable | No (`boundingRect`) | Individual contours + spread check | LAB + KMeans(`k=1`) + CIEDE2000 | No | No (Python/OpenCV) | **No** (no licence) |
| `Yoshi-tech/ChromaCube` | Yes (MJPEG) | No | No (fixed 200×200) | Uniform 3×3 ROI split | Mean BGR → hardcoded HSV | 5-frame RGB avg | No (Flask backend) | **Yes** (MIT) |
| `CubeLabsNZ/CubeCV` | Yes (README) | Unverified | Unverified (submodules) | Submodule (unverified) | Submodule (unverified) | Video stream (unverified) | No (DINO/LangSAM) | **No** (no licence) |
| `johntton/RubikSolver` | Yes | No | No (fixed 300×300) | Uniform 3×3, inner 50% crop | Normalized LAB + k-means | No (20-frame AE/AWB lock) | No (C++/OpenCV) | **No** (GPL-2.0) |
| `MahimanaGIT/Rubiks-Cube-Detector` | Yes | Yes (README) | Rough slope (warp unverified) | Contours + NN fill (README) | Hardcoded RGB `KDTree` | Optical Flow (README) | No (Python/OpenCV) | **No** (no licence) |
| `sebastienlato/cube-solver` | No (2 photos) | Yes (2 photos) | Unverified (src not audited) | Unverified | Unverified | N/A | **Yes** (TS/Vite/Three.js) | **No** (no licence detected) |
| `thx2an/rubik-tutor` | Yes | Adaptable | Guided alignment | Guided 3×3 overlay | CIELAB + Hungarian assignment | Unverified | **Yes** (Canvas/TS) | **Yes** (MIT) |
| `kkoomen/qbr` | Yes | Adaptable | Unverified | Contour + grid sampling | CIEDE2000 + calibration | Unverified | No (Python/OpenCV) | **Yes** (MIT) |
| `dwalton76/rubiks-cube-tracker` | Yes | Yes | Unverified | Square extraction to JSON | Raw RGB only | Unverified | No (Python/OpenCV) | **Yes** (MIT) |
| `dwalton76/rubiks-color-resolver` | N/A | N/A | N/A | Consumes JSON | 3D RGB TSP clustering | N/A | No (Python) | **Yes** (MIT) |
| `JimWid/Rubiks_Cube_Solver` | Yes | Adaptable | Box-based | Model-driven | Model-driven | Unverified | Yes (ONNX Web DL) | **No** (GPL-3.0) |

---

## 5. Academic & Algorithmic Evaluation

| Domain | Reference | Key Takeaway |
| --- | --- | --- |
| **Contour tracing** | Suzuki & Abe (1985), *Border Following* | **[Paper claim]** Basis of `findContours`; candidate for pure-TS outer-quad / sticker tracing |
| **Polygon / quad fit** | Ramer (1972) / Douglas & Peucker (1973) | **[Paper claim]** Lightweight recursive vertex simplification for quad approximation |
| **Temporal smoothing** | Casiez, Roussel & Vogel (2012), *1€ Filter*, ACM CHI '12 | **[Paper claim]** Speed-adaptive low-pass smoothing (jitter suppression when steady, low lag when moving) |
| **Perceptual colour distance** | Sharma, Wu & Dalal (2005), *CIEDE2000*, Color Research & Application | **[Paper claim]** Official implementation notes + test vectors for exact unit-testing of $\Delta E_{00}$ |
| **Colour drift & centre anchors** | Liu et al. (2019), `arXiv:1901.03470` | **[Paper claim]** Offline static models suffer from lighting drift; online anchoring from fixed centres mitigates drift |
| **Constrained assignment** | Kuhn (1955), *The Hungarian Method* | **[Paper claim]** Global 8-non-centre-per-colour assignment; keep raw per-sticker labels provisional and confidence-bearing |

---

## 6. Dataset Evaluation Reconciliation

Full table, exclusions, and pending checks live in [dataset-register.md](./dataset-register.md).

- **`eyeeco/Rubick-s-Cube-Dataset` (`arXiv:1901.03470`):**
  - **[Source-verified]** Contains **0 raw cube dataset image files** (only `1548421393364.png`, a README preview graphic) and **5 CSV files** totalling **6,264 labelled non-empty rows** (`cube1_dark_labels.csv`: 1,350; `cube1_light_labels.csv`: 1,350; `cube2_light_labels.csv`: 1,296; `cube2_right_light_labels.csv`: 1,242; `cube2_up_light_labels.csv`: 1,026). Each row has 4 comma-separated integers (3 channel values + class label `0..5`).
  - **[README claim]** States *"348 images with the same resolution (640 × 480), a total of 18792 color block information"*.
  - **[Independent review — pending reproduction]** Notes the discrepancy between 6,264 CSV rows and 18,792. Note mathematically that $6{,}264 \times 3 = 18{,}792$ (three channel values per row) **and** $348 \times 54 = 18{,}792$ (54 stickers × 348 images); **do not publish either explanation as proven fact** until the original paper/authors confirm the discrepancy.
  - **Suitability:** Suitable **only for experiments on pre-extracted colour features** unless original images and redistribution permissions are established. **No licence file detected.**
- **Hugging Face OBB (`Alabi-Ayobami/rubiks-cube-obb`):**
  - **[Independent review — pending reproduction]** Dataset card reports **148 images** (`143` train, `5` validation) with oriented bounding boxes (OBB).
  - Do **not** describe annotations as perspective-exact, ordered 4-corner face quads without directly inspecting the annotation files. Licence and redistribution rights remain **unresolved**.
- **Kaggle:** `SimpleCube++` (SpyderCube color-constancy target, not Rubik's Cubes) and `Rubik's Cube Patterns (Flags)` (image-level labels only, © Original Authors) are **excluded**.
- **Roboflow Universe:** `cubecorner/rubik-s-cube-sticker-detection-osemo` (CC BY 4.0 reported in search — verify version page before download) plus three secondary candidates pending licence/class audits.

---

## 7. Unresolved Licence, Provenance & Technical Questions

1. **Missing licences (no code/data copying allowed):** `exactful/rubiks-cube-face-detection`, `CubeLabsNZ/CubeCV`, `MahimanaGIT/Rubiks-Cube-Detector`, `sebastienlato/cube-solver`, and `eyeeco/Rubick-s-Cube-Dataset`.
2. **Copyleft restrictions (no code copying):** `johntton/RubikSolver` (`GPL-2.0`) and `JimWid/Rubiks_Cube_Solver` (`GPL-3.0`).
3. **Dataset provenance:** Where are the original 348 raw images referenced by `eyeeco/Rubick-s-Cube-Dataset`? Does `18,792` represent $6{,}264 \times 3$ channel values or $348 \times 54$ blocks in a larger unpublished split?
4. **Hugging Face OBB (`Alabi-Ayobami/rubiks-cube-obb`):** Direct inspection needed to confirm licence, image resolution, whether boxes represent whole cubes vs. single faces, and corner-order semantics.
5. **Roboflow candidates:** Direct version-page check needed for exact licences, counts, resolutions, and white/yellow class balance.
6. **External code audits pending if relevant later:** `CubeLabsNZ/CubeCV` submodules, `sebastienlato/cube-solver` `src/` vision pipeline, and truncated tails of `Detect.py` / `ColorDetector.cpp`.
7. **Browser camera controls:** `MediaStreamTrack` exposure/white-balance lock support varies across browsers/OSes (**[Assumption]**; must be tested on real devices during live capture).
