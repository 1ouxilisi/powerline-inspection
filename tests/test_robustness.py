import unittest

import numpy as np

from powerline_inspect.robustness import (
    CONDITIONS,
    apply_condition,
    evaluate_condition_records,
    summarize_conditions,
)


class RobustnessTest(unittest.TestCase):
    def test_conditions_are_deterministic_and_preserve_shape(self):
        img = np.full((48, 64, 3), 128, dtype=np.uint8)
        img[:10, :, :] = 255
        for name, _, _ in CONDITIONS:
            a = apply_condition(img, name, seed=7)
            b = apply_condition(img, name, seed=7)
            self.assertEqual(a.shape, img.shape)
            self.assertEqual(a.dtype, np.uint8)
            self.assertTrue(np.array_equal(a, b), name)
        self.assertTrue(np.array_equal(img, np.where(img < 128, img, img)))  # 输入未被原地改写
        self.assertTrue(np.array_equal(apply_condition(img, "clean"), img))
        self.assertLess(int(apply_condition(img, "brightness_down").mean()), int(img.mean()))
        self.assertGreater(int(apply_condition(img, "brightness_up").mean()), int(img.mean()))
        self.assertFalse(np.array_equal(apply_condition(img, "noise_sigma12", seed=1),
                                        apply_condition(img, "noise_sigma12", seed=2)))
        with self.assertRaises(ValueError):
            apply_condition(img, "unknown_condition")
        with self.assertRaises(ValueError):
            apply_condition(img.astype(np.float32), "clean")

    def test_condition_metrics_perfect_prediction(self):
        recs = [
            {"id": "a", "gts": [{"class_name": "defect", "bbox": [10, 10, 40, 40]},
                                {"class_name": "insulator", "bbox": [0, 0, 100, 100]}],
             "defect_events": [{"class_name": "defect", "confidence": 0.9, "level": "critical", "bbox_px": [10, 10, 40, 40]}],
             "insulator_count": 1},
            {"id": "b", "gts": [{"class_name": "insulator", "bbox": [0, 0, 100, 100]}],
             "defect_events": [], "insulator_count": 1},
        ]
        m = evaluate_condition_records(recs, iou_thr=0.5)
        self.assertEqual((m["defect_images"], m["normal_images"]), (1, 1))
        self.assertEqual((m["defect_images_flagged"], m["missed_defect_images"]), (1, []))
        self.assertEqual((m["normal_images_flagged"], m["normal_flagged_ids"]), (0, []))
        self.assertEqual((m["box_tp"], m["box_fp"], m["box_fn"]), (1, 0, 0))
        self.assertEqual((m["box_precision"], m["box_recall"], m["box_f1"]), (1.0, 1.0, 1.0))
        self.assertEqual(m["critical_defect_boxes"], 1)
        self.assertEqual(m["mean_insulator_count"], 1.0)

    def test_condition_metrics_false_positive_miss_and_duplicate(self):
        recs = [
            {"id": "def_a", "gts": [{"class_name": "defect", "bbox": [10, 10, 40, 40]}],
             "defect_events": [], "insulator_count": 0},
            {"id": "def_b", "gts": [{"class_name": "defect", "bbox": [10, 10, 40, 40]}],
             "defect_events": [{"class_name": "defect", "confidence": 0.8, "level": "critical", "bbox_px": [10, 10, 40, 40]},
                               {"class_name": "defect", "confidence": 0.6, "level": "warn", "bbox_px": [10, 10, 40, 40]}],
             "insulator_count": 2},
            {"id": "norm", "gts": [{"class_name": "insulator", "bbox": [0, 0, 50, 50]}],
             "defect_events": [{"class_name": "defect", "confidence": 0.4, "level": "warn", "bbox_px": [5, 5, 20, 20]}],
             "insulator_count": 1},
        ]
        m = evaluate_condition_records(recs)
        self.assertEqual(m["defect_images"], 2)
        self.assertEqual(m["defect_images_flagged"], 1)
        self.assertEqual(m["missed_defect_images"], ["def_a"])
        self.assertEqual(m["defect_image_recall"], 0.5)
        self.assertEqual(m["normal_images_flagged"], 1)
        self.assertEqual(m["normal_flagged_ids"], ["norm"])
        self.assertEqual(m["normal_image_false_alarm_rate"], 1.0)
        self.assertEqual((m["box_tp"], m["box_fp"], m["box_fn"]), (1, 2, 1))
        self.assertEqual(m["predicted_defect_boxes"], 3)
        self.assertEqual(m["critical_defect_boxes"], 1)
        self.assertAlmostEqual(m["box_precision"], 1 / 3, places=4)
        self.assertEqual(m["box_recall"], 0.5)
        self.assertAlmostEqual(m["box_f1"], 0.4, places=4)

    def test_summarize_conditions_delta_and_worst(self):
        clean = {"id": "clean", "defect_image_recall": 0.96, "normal_images_flagged": 0,
                 "box_precision": 0.98, "box_recall": 0.96, "box_f1": 0.97, "predicted_defect_boxes": 49}
        blur = {"id": "blur_sigma2", "defect_image_recall": 0.50, "normal_images_flagged": 2,
                "box_precision": 0.60, "box_recall": 0.50, "box_f1": 0.55, "predicted_defect_boxes": 40}
        light = {"id": "brightness_down", "defect_image_recall": 0.90, "normal_images_flagged": 0,
                 "box_precision": 0.95, "box_recall": 0.90, "box_f1": 0.92, "predicted_defect_boxes": 47}
        out = summarize_conditions([clean, blur, light])
        self.assertEqual(out["baseline_id"], "clean")
        self.assertEqual(out["summary"]["worst_defect_image_recall"], {"id": "blur_sigma2", "value": 0.50})
        self.assertEqual(out["summary"]["worst_box_f1"], {"id": "blur_sigma2", "value": 0.55})
        self.assertEqual(out["summary"]["worst_normal_images_flagged"], {"id": "blur_sigma2", "value": 2})
        by_id = {c["id"]: c for c in out["conditions"]}
        self.assertNotIn("delta_vs_clean", by_id["clean"])
        self.assertEqual(by_id["blur_sigma2"]["delta_vs_clean"]["defect_image_recall"], -0.46)
        self.assertEqual(by_id["blur_sigma2"]["delta_vs_clean"]["normal_images_flagged"], 2)
        self.assertEqual(by_id["blur_sigma2"]["delta_vs_clean"]["box_f1"], -0.42)
        self.assertEqual(summarize_conditions([]), {})


if __name__ == "__main__":
    unittest.main()
