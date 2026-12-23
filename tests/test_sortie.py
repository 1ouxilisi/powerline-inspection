"""统一复核单汇总单测（不加载权重）。"""
import json
import tempfile
import unittest
from pathlib import Path

from powerline_inspect.sortie import (
    build_sortie_report,
    pick_review_queue,
    render_sortie_html,
    write_sortie_outputs,
)


def corridor_item(id_, level, critical, top_cls, score, warn=0, info=0):
    return {
        "id": id_,
        "image": id_ + ".jpg",
        "summary": {
            "counts": {"critical": critical, "warn": warn, "info": info},
            "max_level": level,
            "top_events": [{"class_name": top_cls, "risk_score": score}],
        },
        "annotated_rel": f"items/{id_}_annotated.jpg",
        "report_rel": f"items/{id_}_report.json",
    }


def insulator_item(id_, level, defects, critical, conf, insulators=1):
    return {
        "id": id_,
        "image": id_ + ".jpg",
        "summary": {
            "defect_count": defects,
            "critical_count": critical,
            "warn_count": defects - critical,
            "insulator_count": insulators,
            "max_defect_confidence": conf,
            "max_level": level,
        },
        "annotated_rel": f"items/{id_}_annotated.jpg",
        "report_rel": f"items/{id_}_report.json",
    }


class TestSortie(unittest.TestCase):
    def make_reports(self):
        corridor = {
            "manifest": "m&m",
            "totals": {"images": 3, "events": 7, "critical": 3, "warn": 2, "info": 2},
            "images_with_critical": 2,
            "corridor_modes": ["metric_gsd"],
            "items": [
                corridor_item("c_high", "critical", 2, "truck", 88.0, 1, 1),
                corridor_item("c_low", "critical", 1, "car", 71.0),
                corridor_item("c_warn", "warn", 0, "bicycle", 45.0),
                corridor_item("c_third", "critical", 1, "bus", 75.0),
            ],
        }
        insulator = {
            "name": "ins_batch",
            "totals": {"images": 5, "with_defect": 2, "with_critical": 2,
                       "defects": 2, "critical": 2, "warn": 0, "insulators": 5},
            "items": [
                insulator_item("i_<high>", "critical", 1, 1, 0.88),
                insulator_item("i_low", "critical", 1, 1, 0.73),
                insulator_item("i_none", "none", 0, 0, None),
            ],
        }
        return corridor, insulator

    def test_queue_selects_critical_and_sorts(self):
        corridor, insulator = self.make_reports()
        q = pick_review_queue(corridor, insulator, max_each=2,
                              corridor_root="../batch", insulator_root="../insulator_batch")
        self.assertEqual([x["id"] for x in q], ["c_high", "i_<high>", "i_low", "c_low"])
        self.assertEqual(q[0]["track"], "corridor")
        self.assertEqual(q[1]["score"], 88.0)
        self.assertEqual(q[1]["annotated_rel"],
                         "../insulator_batch/items/i_<high>_annotated.jpg")
        self.assertTrue(all(x["review_status"] == "pending" for x in q))

    def test_totals_and_scope(self):
        corridor, insulator = self.make_reports()
        report = build_sortie_report(corridor, insulator, name="s", generated_at="2026-12-23T12:00:00")
        self.assertEqual(report["totals"], {
            "queued": 5, "corridor_images": 3, "corridor_critical": 3,
            "insulator_images": 5, "insulator_with_defect": 2,
            "sequence_frames": 0, "sequence_tracks": 0, "sequence_persistent": 0,
        })
        self.assertTrue(report["human_review_required"])
        self.assertIn("不是同一次真实巡检", report["scope_note"])
        self.assertEqual(report["corridor"]["dashboard_rel"], "../batch/index.html")
        self.assertEqual(report["insulator"]["report_rel"],
                         "../insulator_batch/insulator_batch_report.json")

    def test_html_escapes_and_links(self):
        corridor, insulator = self.make_reports()
        report = build_sortie_report(corridor, insulator, name="s&s", generated_at="2026-12-23T12:00:00")
        html = render_sortie_html(report)
        self.assertIn("s&amp;s", html)
        self.assertIn("m&amp;m", html)
        self.assertIn("i_&lt;high&gt;", html)
        self.assertNotIn("i_<high>", html)
        self.assertIn('href="../batch/index.html"', html)
        self.assertIn('href="../insulator_batch/insulator_batch_report.json"', html)
        self.assertIn('src="../insulator_batch/items/i_&lt;high&gt;_annotated.jpg"', html)
        self.assertIn('id="review-tbody"', html)
        self.assertIn('data-track="corridor" data-id="c_high"', html)
        self.assertIn('class="review-status status-pending"', html)
        self.assertIn("localStorage", html)
        self.assertIn("导出复核 JSON", html)
        self.assertIn("导入服务台账 JSON", html)
        self.assertIn('id="import-service-file"', html)
        self.assertIn('id="import-status"', html)
        self.assertIn("service_review_ledger", html)
        self.assertIn("service_review_export.example.json", html)
        self.assertIn("addServiceRow", html)
        self.assertIn("origin", html)
        self.assertIn('href="eval/index.html"', html)
        self.assertIn("走廊验证集评估", html)
        self.assertIn('data-track-filter="corridor"', html)
        self.assertIn('data-track-filter="insulator"', html)
        self.assertIn("trackFilter", html)
        seq = {"name": "seq", "totals": {"frames": 3, "events": 10, "tracks": 4,
                                         "persistent_tracks": 2, "merged_events": 6}}
        report_seq = build_sortie_report(corridor, insulator, sequence=seq, name="s")
        html_seq = render_sortie_html(report_seq)
        self.assertIn("多帧时序：3 帧 / 10 事件 → 4 条 track", html_seq)
        self.assertIn('href="../sequence/index.html"', html_seq)
        self.assertEqual(report_seq["totals"]["sequence_frames"], 3)
        report_fail = build_sortie_report(corridor, insulator, name="s",
                                          failure_gallery_rel="../failure_cases/index.html")
        html_fail = render_sortie_html(report_fail)
        self.assertIn('href="../failure_cases/index.html"', html_fail)
        self.assertIn("已知失败样例", html_fail)

    def test_write_outputs_and_empty_queue(self):
        corridor, insulator = self.make_reports()
        corridor["items"] = []
        insulator["items"] = []
        report = build_sortie_report(corridor, insulator, name="empty",
                                     generated_at="2026-12-23T12:00:00")
        with tempfile.TemporaryDirectory() as td:
            out = write_sortie_outputs(td, report)
            saved = json.loads(Path(out["sortie_report_json"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["totals"]["queued"], 0)
            self.assertIn("没有需要立即复核", Path(out["sortie_html"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
