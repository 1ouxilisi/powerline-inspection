"""确定性风险规则单测（不需要加载 YOLO 权重）。"""
import unittest

from powerline_inspect.rules import (
    evaluate_detections,
    risk_level,
    summarize_events,
)

CORRIDOR = [[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]]


def det(cls, conf, bbox):
    return {"class_name": cls, "confidence": conf, "bbox": bbox}


class TestRiskRules(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(risk_level(80), "critical")
        self.assertEqual(risk_level(70), "critical")
        self.assertEqual(risk_level(50), "warn")
        self.assertEqual(risk_level(39.9), "info")

    def test_truck_inside_is_critical(self):
        events = evaluate_detections(
            [det("truck", 0.8, [450, 450, 550, 550])], CORRIDOR, 1000, 1000
        )
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["level"], "critical")
        self.assertTrue(events[0]["inside_corridor"])
        self.assertAlmostEqual(events[0]["risk_score"], 80.0)

    def test_car_inside_is_warn(self):
        events = evaluate_detections(
            [det("car", 0.7, [450, 450, 550, 550])], CORRIDOR, 1000, 1000
        )
        self.assertEqual(events[0]["risk_score"], 63.0)
        self.assertEqual(events[0]["level"], "warn")

    def test_outside_far_is_filtered(self):
        events = evaluate_detections(
            [det("car", 0.9, [930, 450, 970, 490])], CORRIDOR, 1000, 1000
        )
        self.assertEqual(events, [])

    def test_outside_near_uses_buffer(self):
        # 中心 x=800，离边界 100px；bbox 半宽 20px，有效距离 80px；
        # buffer=120px，proximity=1-80/120=0.3333。
        events = evaluate_detections(
            [det("car", 0.5, [780, 450, 820, 550])], CORRIDOR, 1000, 1000
        )
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0]["inside_corridor"])
        self.assertAlmostEqual(events[0]["proximity"], 1 / 3, places=3)
        self.assertEqual(events[0]["level"], "info")

    def test_unknown_class_and_low_conf_ignored(self):
        events = evaluate_detections([
            det("insulator", 0.99, [450, 450, 550, 550]),
            det("truck", 0.10, [450, 450, 550, 550]),
        ], CORRIDOR, 1000, 1000)
        self.assertEqual(events, [])

    def test_metric_gsd_mode_uses_meter_buffer(self):
        # gsd=5cm/px, buffer_m=8m → buffer_px=160。
        # 中心 x=800 距边界 100px；bbox 半宽 20px → 有效 80px = 4m；
        # proximity = 1 - 80/160 = 0.5；score = 0.9*0.5*0.5*100 = 22.5。
        events = evaluate_detections(
            [det("car", 0.5, [780, 450, 820, 550])], CORRIDOR, 1000, 1000,
            gsd_cm_per_px=5.0, buffer_m=8.0,
        )
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]["proximity"], 0.5, places=3)
        self.assertAlmostEqual(events[0]["edge_distance_m"], 4.0, places=2)
        self.assertEqual(events[0]["risk_score"], 22.5)

    def test_metric_gsd_inside_zero_distance(self):
        events = evaluate_detections(
            [det("truck", 0.8, [450, 450, 550, 550])], CORRIDOR, 1000, 1000,
            gsd_cm_per_px=5.0, buffer_m=8.0,
        )
        self.assertEqual(events[0]["edge_distance_m"], 0.0)
        self.assertEqual(events[0]["risk_score"], 80.0)

    def test_invalid_gsd_raises(self):
        with self.assertRaises(ValueError):
            evaluate_detections([], CORRIDOR, 1000, 1000, gsd_cm_per_px=0)
        with self.assertRaises(ValueError):
            evaluate_detections([], CORRIDOR, 1000, 1000, buffer_m=-1)

    def test_summary_counts_and_top(self):
        events = evaluate_detections([
            det("pedestrian", 0.5, [450, 450, 550, 550]),
            det("truck", 0.8, [450, 450, 550, 550]),
            det("car", 0.5, [780, 450, 820, 550]),
        ], CORRIDOR, 1000, 1000)
        summary = summarize_events(events)
        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["max_level"], "critical")
        self.assertEqual(summary["counts"]["critical"], 1)
        self.assertEqual(summary["top_events"][0]["class_name"], "truck")


if __name__ == "__main__":
    unittest.main()