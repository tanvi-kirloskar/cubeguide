# E1.1b.4 — Track R2 Capture & Validation Protocol

> **Status:** Prepared — **Track R2 images have NOT been captured yet.**
> **Purpose:** Collect a small, **untuned held-out** real-cube validation batch (`~10–15` frames) under normal indoor front-lit lighting to test robustness of **unchanged** A1, A2, and B against Track R1's backlit worst-case pilot.

---

## 1. Strict Dataset Separation & Provenance Rules

- **Dataset ID:** `REC-E1-002-r2-frontlit`
- **Track:** `R`
- **Condition Group (Capture Lab):** `R2`
- **Target local folder (gitignored):** `local-data/e1-real/REC-E1-002-r2-frontlit/`
- **Exported annotation JSON:** `REC-E1-002-r2-frontlit_annotations.json`
- **Preserved untouched:**
  - `local-data/e1-real/REC-E1-001-pilot/` (Track R1 — `n = 6` backlit pilot, Pass 1/2/3 JSONs + 6 PNGs)
  - `tests/fixtures/synthetic/` (Track S — 14 positives + 3 negatives)
- **Anti-leakage rule:** **Do NOT tune** Candidate A, Candidate B, or the frozen edge baseline (`g3 + Sobel + NMS + hyst 25/75, 8-conn @ 640×360`) on R2 and then claim R2 is independent validation. Evaluate R2 **frozen** first and record raw outputs. Any post-R2 tuning must be logged separately as exploratory.
- **No duplicate frames:** `run-r2-evaluation.mjs` checks R2 SHA-256 hashes against R1 to ensure zero accidental reuse.

---

## 2. Target Capture Matrix (`12` Core + Optional `3` = `12–15` Frames)

**Lighting setup:** Normal indoor **front-lit** lighting (overhead room light and/or window/lamp **behind the laptop/camera**, facing the cube — NOT behind the cube). Avoid direct harsh spotlight glare if possible; note any glare in `lightingNote`.

| ID | Category | View / Pose | Cube Face / Notes | Required? |
|---|---|---|---|---|
| `R2_01` | Frontal | Straight-on (`~0°`), centred, medium distance (~40% frame height) | **White centre** (tests low outer contrast without backlighting) | Core |
| `R2_02` | Frontal | Straight-on (`~0°`), centred, medium distance | **Red or Orange centre** | Core |
| `R2_03` | Frontal | Straight-on (`~0°`), centred, medium distance | **Blue or Green centre** | Core |
| `R2_04` | Rotated | In-plane tilt **`~10°`** (CW or CCW) | Distinct face | Core |
| `R2_05` | Rotated | In-plane tilt **`~20°–25°`** | Distinct face | Core |
| `R2_06` | Rotated | In-plane tilt **`~40°–45°`** (diamond orientation) | Distinct face | Core |
| `R2_07` | Perspective | Tilted left/right (yaw **`~15°–25°`**) | Keep all 4 outer corners visible | Core |
| `R2_08` | Perspective | Tilted up/down (pitch **`~15°–25°`**) | Keep all 4 outer corners visible | Core |
| `R2_09` | Perspective | Combined mild yaw + pitch (**`~15°`** each) | **Yellow centre** if not yet captured | Core |
| `R2_10` | Distance | **Close** (~65–75% of frame height), straight-on | Full face inside frame (no clipped corners) | Core |
| `R2_11` | Distance | **Medium-far** (~30–35% of frame height), straight-on | Cube slightly off-centre left or right | Core |
| `R2_12` | Distance | **Far** (~22–28% of frame height), straight-on | All 9 tiles still individually distinguishable | Core |
| `R2_13` | Occlusion *(opt.)* | Mild finger covering **1 corner/edge tile** | Mark hidden points `occluded (null)` or `partially_occluded` — **do NOT guess** | Optional |
| `R2_NEG_01` | Negative *(opt.)* | Empty hand / room background (**no cube**) | Set `Cube present = false` in Capture Lab | Optional |
| `R2_NEG_02` | Negative *(opt.)* | Rectangular non-cube object (phone, book, mug) (**no cube**) | Set `Cube present = false` in Capture Lab | Optional |

*(Using 12 core + 3 optional gives 15 total frames and provides CubeGuide's first real-world negative-image false-positive check alongside varied real poses.)*

---

## 3. Capture & Annotation Procedure (Capture Lab)

1. Start the local dev server in your terminal (outside sandbox so the browser can reach it):
   ```powershell
   npm.cmd run dev
   ```
   Open `http://127.0.0.1:5173/` in Chrome/Edge.
2. Switch to **Capture Lab**.
3. Set session controls:
   - **Track:** `R`
   - **Dataset ID:** `REC-E1-002-r2-frontlit`
   - **Condition Group:** `R2`
4. Open **Live Camera** and start the webcam (`1280×720` expected; keep exact native resolution).
5. Capture each frame in the matrix above using **Capture PNG**:
   - Hold steady ~1 second to avoid motion blur.
   - Keep the **full visible face** inside the frame (except intentional `R2_13` occlusion).
   - Add a brief `lightingNote` (e.g., `"overhead LED + window behind camera, front-lit"`).
   - Record physical `finish` (`matte` / `glossy` / `frosted` / `unknown`) and `hasCenterLogo` only if clearly inspectable under front light; otherwise leave `unknown`.
6. For **positive** frames (`R2_01`–`R2_13`):
   - Annotate **4 outer corners** (`C0..C3`) clockwise starting top-left of the image view (`TL → TR → BR → BL`). Click **Normalize CW Order** if needed.
   - Annotate **9 tile centres** (`S0..S8`) row-major using the **6× magnifier**.
   - Mark hidden corners/centres strictly as **`Occluded (null)`** — never invent coordinates.
   - Check the **Homography QA** panel (`<= 6%` is a review indicator, not an auto-reject rule).
7. For **negative** frames (`R2_NEG_01`, `R2_NEG_02`):
   - Toggle **Cube present** off (`corners = null`, `stickerCenters = null`).
8. Export the annotation JSON and save **all PNG downloads + the exported JSON** into:
   ```text
   C:\PersonalProjects\CubeGuide\local-data\e1-real\REC-E1-002-r2-frontlit\
   ```
   Rename the exported JSON (without modifying its contents) to:
   ```text
   REC-E1-002-r2-frontlit_annotations.json
   ```
9. Confirm `local-data/` remains ignored by Git (`git check-ignore local-data/`).

---

## 4. Verification & Frozen Read-Only Evaluation

Once R2 files are placed in `local-data/e1-real/REC-E1-002-r2-frontlit/`, run:

```powershell
node experiments/e1-detection/track-r2/run-r2-evaluation.mjs
```

Optional preview overlays (saved **outside** the repo):

```powershell
node experiments/e1-detection/track-r2/run-r2-evaluation.mjs --out-dir C:\Users\TanviKirloskar\.gemini\antigravity\brain\b478c34e-5e45-4aee-af8e-9c061bd9c0aa\scratch\track-r2-previews
```

The script verifies:
- JSON schema validity (`parseCaptureDocumentJson`, `track === 'R'`, `datasetId === 'REC-E1-002-r2-frontlit'`).
- Exact **SHA-256 checksum** for every PNG.
- **Zero duplicate SHA-256 hashes** between R2 and R1 (`REC-E1-001-pilot`).
- Homography QA residuals (`6%` configurable review diagnostic).
- Frozen, untuned evaluation of **A1**, **A2**, and **B** under the audited metric specification (kept strictly separate from Track R1 and Track S).
- Candidate B enclosed-tile counts (`tiles / 9`) to test whether front-lit lighting reduces R1's `53/54` seam-leakage rate.
