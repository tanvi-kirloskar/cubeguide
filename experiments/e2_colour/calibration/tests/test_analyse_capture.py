import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from experiments.e2_colour.calibration.analyse_capture import centre_roi, euclidean_distance, run


class CalibrationHelpersTests(unittest.TestCase):
    def test_centre_roi_is_central_and_smaller_than_frame(self):
        image = np.zeros((1000, 800, 3), dtype=np.uint8)
        roi = centre_roi(image, 0.1)
        self.assertEqual(roi.shape, (100, 80, 3))

    def test_centre_roi_rejects_invalid_fraction(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            centre_roi(image, 0)

    def test_distance_is_euclidean(self):
        self.assertAlmostEqual(euclidean_distance((0, 0, 0), (3, 4, 0)), 5.0)

    def test_distance_rejects_mismatched_vectors(self):
        with self.assertRaises(ValueError):
            euclidean_distance((1, 2), (1, 2, 3))

    def test_run_writes_capture_condition_to_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "local-data"
            session_dir = data_dir / "D01-test" / "capture-test"
            session_dir.mkdir(parents=True)

            entries = []
            samples = [
                ("TEST-1", "sample1.png", "blue", "grey_board_close", (200, 100, 50)),
                ("TEST-2", "sample2.png", "blue", "tabletop_angled", (190, 95, 45)),
            ]
            for sample_id, filename, face_colour, condition, bgr in samples:
                img_path = session_dir / filename
                image = np.full((64, 64, 3), bgr, dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(img_path), image))
                digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
                entries.append({
                    "id": sample_id,
                    "filename": filename,
                    "face_colour": face_colour,
                    "capture_condition": condition,
                    "sha256": digest,
                })

            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps({
                    "dataset_id": "D01-test",
                    "capture_session": "capture-test",
                    "images": entries,
                }),
                encoding="utf-8",
            )
            out_dir = root / "reports"
            run(root, manifest_path, data_dir, out_dir)

            with (out_dir / "e2-calibration-capture-003-measurements.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(
                [(row["id"], row["capture_condition"]) for row in rows],
                [("TEST-1", "grey_board_close"), ("TEST-2", "tabletop_angled")],
            )


if __name__ == "__main__":
    unittest.main()
