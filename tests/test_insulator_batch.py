"""绝缘子缺陷批处理汇总单测（不加载权重）。"""
import csv
import tempfile
import unittest
from pathlib import Path

from powerline_inspect.insulator_batch import (
    build_insulator_batch_report,
    render_dashboard_html,
    write_insulator_batch_outputs,
)


def summary(defects, critical, warn, insulators, level, max_conf):
    return {
        "defect_count": defects,
        "critical_count": critical,
        "warn_count": warn,
        "insulator_count": insulators,
        "max_defect_confidence": max_conf,
        "max_level": level,
    }


class TestInsulatorBatch(unittest.TestCase):
    def make_items(self):
        return [
            {
                "id": "normal_0071",
                "image": "0071.jpg",
                "summary": summary(0, 0, 0, 1, "none", None),
                "quality": {"status": "warn", "warning_codes": ["low_resolution"]},
                "annotated_rel": "items/0071_annotated.jpg",
                "report_rel": "items/0071_report.json",
            },
            {
                "id": "defect_<low>&",
                "image": "100.jpg",
                "summary": summary(1, 0, 1, 1, "warn", 0.44),
                "annotated_rel": "items/100_annotated.jpg",
                "report_rel": "items/100_report.json",
            },
            {
                "id": "defect_high",
                "image": "123.jpg",
                "summary": summary(1, 1, 0, 1, "critical", 0.88),
                "annotated_rel": "items/123_annotated.jpg",
                "report_rel": "items/123_report.json",
            },
        ]

    def test_totals_and_sort(self):
        report = build_insulator_batch_report("batch", self.make_items(), "2026-12-23T12:00:00")
        self.assertEqual([i["id"] for i in report["items"]],
                         ["defect_high", "defect_<low>&", "normal_0071"])
        self.assertEqual(report["totals"], {
            "images": 3, "with_defect": 2, "with_critical": 1,
            "defects": 2, "critical": 1, "warn": 1, "insulators": 3,
        })

    def test_html_escapes_and_links(self):
        report = build_insulator_batch_report("b&b", self.make_items(), "2026-12-23T12:00:00")
        html = render_dashboard_html(report)
        self.assertIn("b&amp;b", html)
        self.assertIn("defect_&lt;low&gt;&amp;", html)
        self.assertNotIn("defect_<low>&", html)
        self.assertIn('src="items/123_annotated.jpg"', html)
        self.assertIn('href="items/123_report.json"', html)
        self.assertIn("0.88", html)
        self.assertIn("质量：低分辨率", html)
        self.assertEqual(report["quality_warning_images"], 1)

    def test_write_outputs(self):
        report = build_insulator_batch_report("b", self.make_items(), "2026-12-23T12:00:00")
        with tempfile.TemporaryDirectory() as td:
            out = write_insulator_batch_outputs(td, report)
            for key in ("batch_report_json", "batch_summary_csv", "dashboard_html"):
                self.assertTrue(Path(out[key]).exists())
            with open(out["batch_summary_csv"], encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["item_id"], "defect_high")
            self.assertEqual(rows[0]["max_level"], "critical")
            self.assertEqual(rows[0]["critical"], "1")
            self.assertEqual(rows[2]["item_id"], "normal_0071")

    def test_empty_batch(self):
        report = build_insulator_batch_report("empty", [], "2026-12-23T12:00:00")
        self.assertEqual(report["totals"]["images"], 0)
        self.assertIn("巡检图像", render_dashboard_html(report))


if __name__ == "__main__":
    unittest.main()
