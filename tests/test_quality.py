"""图像质量前置检查单测（不加载权重）。"""
import unittest

import cv2
import numpy as np

from powerline_inspect.quality import assess_image_quality, quality_label


def checkerboard(width=800, height=600, cell=20):
    y, x = np.mgrid[0:height, 0:width]
    board = (((x // cell) + (y // cell)) % 2 * 255).astype(np.uint8)
    return cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)


class TestImageQuality(unittest.TestCase):
    def test_sharp_image_is_ok(self):
        q = assess_image_quality(checkerboard())
        self.assertEqual(q["status"], "ok")
        self.assertEqual(q["warnings"], [])
        self.assertEqual(q["metrics"]["width"], 800)
        self.assertEqual(q["metrics"]["height"], 600)
        self.assertGreater(q["metrics"]["laplacian_var"], 50.0)
        self.assertTrue(q["advisory_only"])

    def test_blur_detected(self):
        blurred = cv2.GaussianBlur(checkerboard(), (0, 0), 12)
        q = assess_image_quality(blurred)
        self.assertIn("blur", q["warning_codes"])
        self.assertEqual(q["status"], "warn")

    def test_low_resolution_detected(self):
        q = assess_image_quality(checkerboard(320, 240, cell=8))
        self.assertIn("low_resolution", q["warning_codes"])

    def test_dark_and_bright_detected(self):
        dark = np.zeros((600, 800, 3), dtype=np.uint8)
        bright = np.full((600, 800, 3), 255, dtype=np.uint8)
        self.assertIn("underexposed", assess_image_quality(dark)["warning_codes"])
        self.assertIn("overexposed", assess_image_quality(bright)["warning_codes"])

    def test_thresholds_override_and_label(self):
        q = assess_image_quality(
            checkerboard(), min_side=2000, blur_threshold=1e9,
        )
        self.assertEqual(q["warning_codes"], ["low_resolution", "blur"])
        self.assertEqual(quality_label("blur"), "疑似模糊")
        self.assertEqual(quality_label("unknown"), "unknown")

    def test_invalid_image_raises(self):
        with self.assertRaises(ValueError):
            assess_image_quality(None)
        with self.assertRaises(ValueError):
            assess_image_quality(np.zeros((2, 2, 2, 2), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()