"""绝缘子/缺陷检测报告逻辑单测（不需要模型权重）。"""
import unittest

from powerline_inspect.insulator import evaluate_defect_detections


def det(cls, conf, bbox=(100, 100, 200, 180)):
    return {"class_name": cls, "confidence": conf, "bbox": list(bbox)}


class TestInsulatorRules(unittest.TestCase):
    def test_no_defect_is_none(self):
        r = evaluate_defect_detections([det("insulator", 0.9)], 1152, 864)
        self.assertEqual(r["summary"]["defect_count"], 0)
        self.assertEqual(r["summary"]["insulator_count"], 1)
        self.assertEqual(r["summary"]["max_level"], "none")

    def test_high_conf_defect_is_critical(self):
        r = evaluate_defect_detections(
            [det("defect", 0.72), det("insulator", 0.95)], 1152, 864
        )
        self.assertEqual(r["summary"]["max_level"], "critical")
        self.assertEqual(r["defect_events"][0]["level"], "critical")
        self.assertEqual(r["defect_events"][0]["risk_score"], 72.0)
        self.assertEqual(r["summary"]["max_defect_confidence"], 0.72)

    def test_low_conf_defect_is_warn(self):
        r = evaluate_defect_detections([det("defect", 0.40)], 1152, 864)
        self.assertEqual(r["summary"]["max_level"], "warn")
        self.assertEqual(r["defect_events"][0]["level"], "warn")
        # 默认运行点为 0.35：低于阈值的缺陷不进入报告。
        r2 = evaluate_defect_detections([det("defect", 0.30)], 1152, 864)
        self.assertEqual(r2["summary"]["defect_count"], 0)

    def test_filters_and_sorts(self):
        r = evaluate_defect_detections([
            det("defect", 0.60),
            det("defect", 0.80),
            det("car", 0.99),
            det("defect", 0.10),
            det("insulator", 0.70, (10, 10, 10, 10)),
        ], 1152, 864, min_conf=0.25)
        self.assertEqual([e["confidence"] for e in r["defect_events"]], [0.8, 0.6])
        self.assertEqual(r["summary"]["insulator_count"], 0)
        self.assertEqual(r["summary"]["defect_count"], 2)

    def test_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            evaluate_defect_detections([], 100, 100, min_conf=0.8, critical_conf=0.5)
        with self.assertRaises(ValueError):
            evaluate_defect_detections([], 100, 100, min_conf=0)


if __name__ == "__main__":
    unittest.main()