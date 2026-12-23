"""全图 + 切片融合逻辑单测（不加载权重）。"""
import unittest

from powerline_inspect.ensemble import (
    box_iou,
    fuse_insulator_detections,
    nms_detections,
    tile_windows,
)


def defect(conf, bbox, tile=None):
    item = {"class_name": "defect", "confidence": conf, "bbox": bbox}
    if tile is not None:
        item["tile"] = tile
    return item


class TestEnsemble(unittest.TestCase):
    def test_tile_windows_cover_and_overlap(self):
        wins = tile_windows(1000, 800, rows=2, cols=2, overlap=0.3)
        self.assertEqual([w["id"] for w in wins], ["r0c0", "r0c1", "r1c0", "r1c1"])
        w00, w01, w10, w11 = wins
        self.assertEqual((w00["x0"], w00["y0"]), (0, 0))
        self.assertEqual((w00["x1"], w00["y1"]), (650, 520))
        self.assertEqual((w01["x0"], w01["x1"]), (350, 1000))
        self.assertEqual((w10["y0"], w10["y1"]), (280, 800))
        self.assertEqual((w11["x0"], w11["x1"]), (350, 1000))
        with self.assertRaises(ValueError):
            tile_windows(0, 10)
        with self.assertRaises(ValueError):
            tile_windows(10, 10, overlap=1.0)

    def test_box_iou_and_nms(self):
        a = [0, 0, 10, 10]
        b = [5, 0, 15, 10]
        self.assertAlmostEqual(box_iou(a, b), 50 / 150)
        self.assertEqual(box_iou(a, [20, 20, 30, 30]), 0.0)
        kept = nms_detections(
            [defect(0.8, a), defect(0.6, [1, 0, 11, 10]), defect(0.5, [50, 50, 60, 60])],
            iou_threshold=0.5,
        )
        self.assertEqual([round(d["confidence"], 1) for d in kept], [0.8, 0.5])

    def test_tile_needs_consensus_or_full_support(self):
        full = [{"class_name": "insulator", "confidence": 0.9, "bbox": [0, 0, 100, 100]}]
        tiles = [
            defect(0.675, [40, 40, 70, 60], "r0c0"),
            defect(0.501, [41, 40, 70, 60], "r0c1"),
            defect(0.502, [40, 41, 70, 61], "r1c0"),
            # single-tile high conf should be rejected
            defect(0.99, [200, 200, 230, 220], "r0c0"),
            # two-tile but low mean support (<0.50) should be rejected
            defect(0.40, [300, 300, 330, 320], "r0c0"),
            defect(0.45, [300, 300, 330, 320], "r1c1"),
        ]
        defects, insulators, stats = fuse_insulator_detections(full, tiles)
        self.assertEqual(len(defects), 1)
        self.assertEqual(len(insulators), 1)
        self.assertAlmostEqual(defects[0]["confidence"], 0.675)
        self.assertEqual(stats["accepted_tile_defects"], 1)
        self.assertEqual(stats["rejected_tile_defects"], 2)

    def test_full_overlap_accepts_single_tile_and_dedupes(self):
        full = [defect(0.86, [50, 50, 80, 70]), defect(0.39, [50, 50, 80, 70])]
        tiles = [defect(0.84, [51, 50, 80, 70], "r1c0")]
        defects, _, stats = fuse_insulator_detections(full, tiles)
        self.assertEqual(len(defects), 1)
        self.assertAlmostEqual(defects[0]["confidence"], 0.86)
        self.assertEqual(defects[0]["source"], "full+tiled")
        self.assertEqual(stats["accepted_tile_defects"], 1)

    def test_full_only_and_conf_filtering(self):
        full = [
            {"class_name": "insulator", "confidence": 0.35, "bbox": [0, 0, 10, 10]},
            {"class_name": "insulator", "confidence": 0.34, "bbox": [20, 20, 30, 30]},
            defect(0.35, [40, 40, 50, 50]),
            defect(0.34, [60, 60, 70, 70]),
        ]
        defects, insulators, _ = fuse_insulator_detections(full, [])
        self.assertEqual(len(defects), 1)
        self.assertEqual(len(insulators), 1)


if __name__ == "__main__":
    unittest.main()