# Test Fixtures

- `synthetic/` contains **deterministic, zero-dependency synthetic fixtures** (`types.ts`, `generator.ts`, `catalog.json`) for pre-E1 and pre-E2 verification.
- Every synthetic fixture is explicitly labelled `synthetic: true` and registered in `docs/phase-0/dataset-register.md`.
- Synthetic fixtures are strictly kept separate from future real-world datasets and **do not prove real-world camera accuracy**.
- **No external real-world datasets are stored in this repository.**
