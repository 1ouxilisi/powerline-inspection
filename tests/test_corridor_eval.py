import tempfile
import unittest
from pathlib import Path

from powerline_inspect.corridor_eval import (
    SYNTHETIC_CORRIDOR_POLYGON,
    box_iou,
    box_iou_matrix,
    compute_ap,
    evaluate_corridor_events,
    evaluate_detection_map,
    greedy_match,
    load_yolo_labels,
    operating_point_metrics,
)


class CorridorEvalTest(unittest.TestCase):
    def test_load_yolo_labels_and_box_iou(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.txt"
            p.write_text("0 0.5 0.5 0.2 0.2\nbad line\n99 0.5 0.5 0.1 0.1\n3 0.3 0.4 0.1 0.2\n", encoding="utf-8")
            gts = load_yolo_labels(p, 1000, 500)
        self.assertEqual(len(gts), 2)
        self.assertEqual(gts[0]["class_name"], "pedestrian")
        self.assertEqual(gts[0]["bbox"], [400.0, 200.0, 600.0, 300.0])
        self.assertEqual(gts[1]["class_name"], "car")
        self.assertEqual(gts[1]["bbox"], [250.0, 150.0, 350.0, 250.0])
        self.assertEqual(load_yolo_labels(Path(td) / "missing.txt", 100, 100), [])
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 50.0 / 150.0, places=6)
        mat = box_iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [20, 20, 30, 30]])
        self.assertEqual(mat.shape, (1, 2))
        self.assertAlmostEqual(mat[0, 0], 1.0)
        self.assertEqual(mat[0, 1], 0.0)
        self.assertEqual(box_iou_matrix([], [[0, 0, 1, 1]]).shape, (0, 1))

    def test_greedy_match_is_class_aware_and_deduplicates_gt(self):
        gts = [
            {"class_name": "car", "bbox": [0, 0, 100, 100]},
            {"class_name": "van", "bbox": [200, 0, 300, 100]},
        ]
        preds = [
            {"class_name": "car", "confidence": 0.9, "bbox": [0, 0, 100, 100]},
            {"class_name": "car", "confidence": 0.8, "bbox": [2, 2, 102, 102]},
            {"class_name": "truck", "confidence": 0.95, "bbox": [200, 0, 300, 100]},
        ]
        m = greedy_match(preds, gts, iou_thr=0.5)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fp"], 2)
        self.assertEqual(m["fn"], 1)
        self.assertEqual(m["matched_pred_indices"], [0])
        self.assertEqual(m["matched_gt_indices"], [0])

    def test_detection_map_and_operating_point(self):
        gt = [{"class_name": "car", "bbox": [0, 0, 100, 100]},
              {"class_name": "car", "bbox": [200, 0, 300, 100]}]
        preds = [{"class_name": "car", "confidence": 0.9, "bbox": [0, 0, 100, 100]},
                 {"class_name": "car", "confidence": 0.8, "bbox": [200, 0, 300, 100]}]
        recs = [{"width": 400, "height": 400, "gts": gt, "preds": preds}]
        det = evaluate_detection_map(recs)
        self.assertEqual(det["mAP50"], 1.0)
        self.assertEqual(det["mAP50_95"], 1.0)
        self.assertEqual(det["per_class"]["car"]["ap50"], 1.0)
        self.assertEqual(det["gt_instances"], 2)
        self.assertEqual(det["predictions"], 2)
        op = operating_point_metrics(recs, conf_thr=0.25, iou_thr=0.5)
        self.assertEqual((op["tp"], op["fp"], op["fn"]), (2, 0, 0))
        self.assertEqual((op["precision"], op["recall"], op["f1"]), (1.0, 1.0, 1.0))

    def test_ap_partial_recall_and_low_conf_filter(self):
        self.assertEqual(compute_ap([], []), 0.0)
        ap = compute_ap([0.5, 0.5], [1.0, 0.5])
        self.assertAlmostEqual(ap, 0.505, places=3)
        recs = [
            {"width": 1000, "height": 1000,
             "gts": [{"class_name": "car", "bbox": [0, 0, 100, 100]},
                     {"class_name": "car", "bbox": [200, 0, 300, 100]}],
             "preds": [{"class_name": "car", "confidence": 0.9, "bbox": [0, 0, 100, 100]},
                       {"class_name": "car", "confidence": 0.1, "bbox": [200, 0, 300, 100]}]},
        ]
        det = evaluate_detection_map(recs)
        # AP 评估包含低分预测（低分阈值只影响工作点/事件，不影响 AP 列表）
        self.assertEqual(det["mAP50"], 1.0)
        self.assertEqual(det["mAP50_95"], 1.0)
        det_fp_first = evaluate_detection_map([{
            "width": 1000, "height": 1000,
            "gts": [{"class_name": "car", "bbox": [0, 0, 100, 100]}],
            "preds": [{"class_name": "car", "confidence": 0.9, "bbox": [500, 500, 600, 600]},
                      {"class_name": "car", "confidence": 0.8, "bbox": [0, 0, 100, 70]}],
        }])
        # 匹配框 IoU≈0.7：仅 0.50–0.70 档位算 TP，所以 mAP50≈0.505、mAP50-95 约为其一半
        self.assertAlmostEqual(det_fp_first["mAP50"], 0.505, places=3)
        self.assertLess(det_fp_first["mAP50_95"], det_fp_first["mAP50"])
        op = operating_point_metrics(recs, conf_thr=0.25, iou_thr=0.5)
        self.assertEqual((op["tp"], op["fp"], op["fn"]), (1, 0, 1))
        self.assertEqual(op["total_predictions"], 1)
        self.assertAlmostEqual(op["per_class"]["car"]["fn"] and 0.5, 0.5)

    def test_corridor_events_match_rule_geometry_and_clean_false_alarm(self):
        # 合成走廊中心在 x≈500；车在走廊内，另一辆车远在左侧缓冲区外。
        recs = [
            {"width": 1000, "height": 1000,
             "gts": [{"class_name": "car", "bbox": [460, 400, 540, 600]},
                     {"class_name": "car", "bbox": [10, 400, 60, 600]},
                     {"class_name": "boat", "bbox": [460, 300, 540, 500]}],
             "preds": [{"class_name": "car", "confidence": 0.9, "bbox": [460, 400, 540, 600]},
                       {"class_name": "car", "confidence": 0.8, "bbox": [465, 405, 545, 605]}]},
            {"width": 1000, "height": 1000,
             "gts": [{"class_name": "car", "bbox": [10, 400, 60, 600]}],
             "preds": [{"class_name": "car", "confidence": 0.7, "bbox": [460, 400, 540, 600]},
                       {"class_name": "car", "confidence": 0.1, "bbox": [460, 400, 540, 600]}]},
        ]
        ev = evaluate_corridor_events(recs, SYNTHETIC_CORRIDOR_POLYGON, iou_thr=0.5,
                                      gsd_cm_per_px=5.0, buffer_m=8.0, min_conf=0.25)
        self.assertEqual(ev["gt_events"], 1)
        self.assertEqual(ev["pred_events"], 3)
        self.assertEqual((ev["tp"], ev["fp"], ev["fn"]), (1, 2, 0))
        self.assertEqual(ev["precision"], round(1 / 3, 4))
        self.assertEqual(ev["recall"], 1.0)
        self.assertEqual(ev["per_class"]["car"]["gt"], 1)
        self.assertEqual(ev["per_class"]["car"]["pred"], 3)
        self.assertEqual(ev["image_level"]["images_with_gt_events"], 1)
        self.assertEqual(ev["image_level"]["images_with_gt_events_hit"], 1)
        self.assertEqual(ev["image_level"]["images_without_gt_events"], 1)
        self.assertEqual(ev["image_level"]["clean_images_flagged"], 1)
        self.assertEqual(ev["image_level"]["clean_image_false_alarm_rate"], 1.0)
        # 归一化代理模式（不给 GSD）与米制模式的缓冲几何不同，但仍能命中走廊内车
        ev_norm = evaluate_corridor_events(recs[:1], SYNTHETIC_CORRIDOR_POLYGON, gsd_cm_per_px=None)
        self.assertEqual(ev_norm["gt_events"], 1)


if __name__ == "__main__":
    unittest.main()
