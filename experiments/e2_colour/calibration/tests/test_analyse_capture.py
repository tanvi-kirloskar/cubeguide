import unittest

import numpy as np

from experiments.e2_colour.calibration.analyse_capture import centre_roi, euclidean_distance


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


if __name__ == "__main__":
    unittest.main()
