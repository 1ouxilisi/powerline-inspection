"""复核台账单测：记录、状态更新、导出、文件持久化与校验。"""
import json
import tempfile
import unittest
from pathlib import Path

from powerline_inspect.review_ledger import (
    ReviewLedger,
    sanitize_image_name,
)


def sample_result(*, defects=1, critical=1, warn=0, conf=0.82, quality="ok"):
    return {
        "model": {"weights": "fake.onnx"},
        "operating_point": {"conf": 0.35, "critical_conf": 0.5},
        "image_quality": {"status": quality, "warning_codes": [] if quality == "ok" else ["low_resolution"]},
        "summary": {
            "defect_count": defects,
            "critical_count": critical,
            "warn_count": warn,
            "insulator_count": 1,
            "max_defect_confidence": conf if defects else None,
            "max_level": "critical" if critical else ("warn" if defects else "none"),
            "min_conf": 0.35,
            "critical_conf": 0.5,
        },
        "annotated_image_b64": "AAAA",
    }


class TestReviewLedger(unittest.TestCase):
    def test_record_ids_fields_and_prune(self):
        ledger = ReviewLedger(max_items=2)
        a = ledger.record(sample_result(), image_name="dir/018.jpg")
        b = ledger.record(sample_result(defects=0, critical=0, conf=None), image_name="")
        c = ledger.record(sample_result(defects=1, critical=0, warn=1, conf=0.44), image_name="055.jpg")
        self.assertEqual(a["review_id"], "svc-0001")
        self.assertEqual(a["image"], "018.jpg")
        self.assertEqual(a["issue"], "检测到绝缘子缺陷候选")
        self.assertEqual(a["score"], 82.0)
        self.assertEqual(a["review_status"], "pending")
        self.assertNotIn("annotated_image_b64", a)
        self.assertEqual(b["image"], "svc-0002.jpg")
        self.assertEqual(b["issue"], "未检出缺陷候选（正常候选）")
        self.assertEqual(c["review_id"], "svc-0003")
        items = ledger.list_items()
        self.assertEqual([x["review_id"] for x in items], ["svc-0003", "svc-0002"])
        self.assertEqual(ledger.totals(), {
            "items": 2, "pending": 2, "verified": 0, "flagged": 0,
            "insulator_items": 2, "corridor_items": 0, "corridor_with_target": 0,
            "with_defect": 1, "critical": 0, "normal": 1,
        })

    def test_update_status_and_note_validation(self):
        ledger = ReviewLedger()
        ledger.record(sample_result(), image_name="018.jpg")
        updated = ledger.update("svc-0001", status="verified", note=" 已人工确认 ")
        self.assertEqual(updated["review_status"], "verified")
        self.assertEqual(updated["review_note"], "已人工确认")
        again = ledger.update("svc-0001", status="flagged")
        self.assertEqual(again["review_note"], "已人工确认")
        self.assertEqual(ledger.totals()["flagged"], 1)
        with self.assertRaises(ValueError):
            ledger.update("svc-0001", status="done")
        with self.assertRaises(ValueError):
            ledger.update("svc-0001", status="pending", note="x" * 201)
        with self.assertRaises(ValueError):
            ledger.update("svc-0001", status="pending", note=123)
        with self.assertRaises(KeyError):
            ledger.update("svc-9999", status="verified")

    def test_export_schema_and_totals(self):
        ledger = ReviewLedger(max_items=10)
        ledger.record(sample_result(), image_name="018.jpg")
        ledger.record(sample_result(defects=0, critical=0, conf=None), image_name="0071.jpg")
        ledger.update("svc-0001", status="verified", note="ok")
        out = ledger.export(weights="fake.onnx")
        self.assertEqual(out["report_type"], "service_review_ledger")
        self.assertEqual(out["source"]["weights"], "fake.onnx")
        self.assertEqual(out["source"]["persistence"], "memory_only")
        self.assertTrue(out["human_review_required"])
        self.assertEqual(len(out["review_queue"]), 2)
        self.assertEqual(out["totals"]["verified"], 1)
        self.assertEqual(out["totals"]["with_defect"], 1)
        self.assertEqual(out["totals"]["critical"], 1)
        self.assertEqual(out["totals"]["normal"], 1)
        first = out["review_queue"][0]
        for key in ("track", "id", "image", "level", "issue", "score", "metric_label",
                    "detail", "review_status", "review_note", "inspected_at"):
            self.assertIn(key, first)
        self.assertEqual(first["track"], "insulator")

    def test_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ledger.json"
            ledger = ReviewLedger(store_path=path)
            ledger.record(sample_result(), image_name="018.jpg")
            ledger.update("svc-0001", status="verified", note="确认")
            reloaded = ReviewLedger(store_path=path)
            items = reloaded.list_items()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["review_status"], "verified")
            self.assertEqual(items[0]["review_note"], "确认")
            new_item = reloaded.record(sample_result(defects=0, critical=0, conf=None))
            self.assertEqual(new_item["review_id"], "svc-0002")
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["seq"], 2)
            self.assertEqual(len(saved["items"]), 2)
            self.assertEqual(reloaded.export()["source"]["persistence"], "json_file")

    def test_corrupt_store_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ledger.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                ReviewLedger(store_path=path)
            path.write_text(json.dumps({"items": [{"review_id": "svc-0001", "review_status": "bad"}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                ReviewLedger(store_path=path)
            with self.assertRaises(ValueError):
                ReviewLedger(max_items=0)

    def test_sanitize_image_name(self):
        self.assertEqual(sanitize_image_name(None), "")
        self.assertEqual(sanitize_image_name("C:\\tmp\\018.jpg"), "018.jpg")
        self.assertEqual(sanitize_image_name("a/../../b.jpg"), "b.jpg")
        self.assertEqual(sanitize_image_name("x" * 200), "x" * 80)
        self.assertNotIn("\x00", sanitize_image_name("a\x00b.jpg"))


if __name__ == "__main__":
    unittest.main()