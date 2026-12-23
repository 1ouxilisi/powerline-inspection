"""批处理汇总与看板生成单测（不加载权重）。"""
import csv
import tempfile
import unittest
from pathlib import Path

from powerline_inspect.batch import (
    build_batch_report,
    render_dashboard_html,
    write_batch_outputs,
)


def summary(total, critical, warn, info, level, top_cls, top_score):
    return {
        "total": total,
        "counts": {"critical": critical, "warn": warn, "info": info},
        "max_level": level,
        "top_events": [{"class_name": top_cls, "risk_score": top_score}],
    }


class TestBatch(unittest.TestCase):
    def make_items(self):
        return [
            {
                "id": "img_<low>&",
                "image": "a.jpg",
                "context": {"line_id": "L-01", "tower_span": "001-002"},
                "summary": summary(2, 0, 1, 1, "warn", "car", 55.0),
                "quality": {"status": "warn", "warning_codes": ["blur"]},
                "annotated_rel": "items/a_annotated.jpg",
                "report_rel": "items/a_report.json",
            },
            {
                "id": "img_high",
                "image": "b.jpg",
                "context": {"line_id": "L-01", "tower_span": "002-003"},
                "summary": summary(5, 2, 1, 2, "critical", "truck", 88.0),
                "annotated_rel": "items/b_annotated.jpg",
                "report_rel": "items/b_report.json",
            },
            {
                "id": "img_none",
                "image": "c.jpg",
                "context": {},
                "summary": summary(0, 0, 0, 0, "none", "", 0.0),
                "annotated_rel": "items/c_annotated.jpg",
                "report_rel": "items/c_report.json",
            },
        ]

    def test_sort_and_totals(self):
        report = build_batch_report("m", self.make_items(), "2026-12-23T12:00:00")
        self.assertEqual([i["id"] for i in report["items"]],
                         ["img_high", "img_<low>&", "img_none"])
        self.assertEqual(report["totals"],
                         {"images": 3, "events": 7, "critical": 2, "warn": 2, "info": 3})
        self.assertEqual(report["images_with_critical"], 1)

    def test_html_escapes_and_links(self):
        report = build_batch_report("m&m", self.make_items(), "2026-12-23T12:00:00")
        html = render_dashboard_html(report)
        self.assertIn("m&amp;m", html)
        self.assertIn("img_&lt;low&gt;&amp;", html)
        self.assertNotIn("img_<low>&", html)
        self.assertIn('src="items/b_annotated.jpg"', html)
        self.assertIn('href="items/b_report.json"', html)
        self.assertIn("质量：疑似模糊", html)
        self.assertEqual(report["quality_warning_images"], 1)

    def test_write_outputs(self):
        report = build_batch_report("m", self.make_items(), "2026-12-23T12:00:00")
        with tempfile.TemporaryDirectory() as td:
            out = write_batch_outputs(td, report)
            for key in ("batch_report_json", "batch_summary_csv", "dashboard_html"):
                self.assertTrue(Path(out[key]).exists())
            with open(out["batch_summary_csv"], encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["item_id"], "img_high")
            self.assertEqual(rows[0]["max_level"], "critical")
            self.assertEqual(rows[0]["top_class"], "truck")


if __name__ == "__main__":
    unittest.main()