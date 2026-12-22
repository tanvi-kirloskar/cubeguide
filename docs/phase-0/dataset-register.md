# Phase 0 — Dataset Register

Track every recorded clip, public dataset, and synthetic fixture used in E1 and E2.

> **Current status:** No external datasets have been downloaded and no real-world clips have been recorded yet. Synthetic unit-test objects exist only inside `tests/unit/validation.test.ts` to test contract validation.

## Licensing & Provenance Rules

- Record the exact source URL, author/owner, licence, and download date before using any external dataset.
- Verify redistribution rights before committing image or video files to Git.
- Keep large raw media out of the repository unless explicitly approved; prefer checksums or documented local paths.
- Never claim a dataset is available or downloaded until it has been verified locally.

## Registered Datasets & Fixtures

| ID | Name | Type | Experiment(s) | Source | Licence | Annotations | Resolution / Format | Downloaded? | Limitations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| — | None registered yet | — | — | — | — | — | — | No | Physical cube not yet available; awaiting dataset selection |

## Entry Checklist

When adding a new dataset or fixture set, document:

- **ID:** Short unique identifier (e.g., `SYN-E1-001`, `PUB-E2-001`).
- **Source:** Original URL or recording procedure.
- **Licence:** Explicit licence name and link (e.g., CC BY 4.0, MIT, self-recorded).
- **Annotations:** What ground truth is provided (corner coordinates, sticker labels, lighting tags, occlusions).
- **Resolution & format:** Pixel dimensions, aspect ratio, frame rate, codec/image format.
- **Storage location:** Local directory (e.g., `public/fixtures/...` or external path) and whether committed to Git.
- **Known limitations:** Colour cast, compression artifacts, sticker wear, missing lighting diversity, camera bias, or synthetic domain gap.
