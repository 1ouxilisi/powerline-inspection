"""复核台账单测：记录、状态更新、导出、文件持久化与校验。"""
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from powerline_inspect.review_ledger import (
    CSV_COLUMNS,
    ReviewLedger,
    export_reviews_csv,
    merge_review_state_into_export,
    sanitize_image_name,
    select_review_items,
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


    def test_apply_review_state_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "ledger.json"
            ledger = ReviewLedger(store_path=log)
            ledger.record(sample_result(), image_name="018.jpg")  # svc-0001 insulator
            corridor_result = dict(sample_result())
            corridor_result.pop("summary")
            corridor_result["track"] = "corridor"
            corridor_result["summary"] = {"total": 1, "counts": {"critical": 1}, "max_level": "critical",
                                          "top_events": [{"risk_score": 81.2}]}
            ledger.record(corridor_result, image_name="road.jpg")  # svc-0002 corridor
            # 先设置一条已有备注，验证浏览器导出（无 note 字段）不会清空它
            ledger.update("svc-0001", status="pending", note="现场待确认")
            payload = {"report": "demo_sortie", "items": [
                {"track": "insulator", "id": "svc-0001", "status": "verified"},
                {"track": "corridor", "id": "svc-0002", "status": "flagged", "note": "需复拍"},
                {"track": "corridor", "id": "svc-0001", "status": "verified"},  # track 不匹配 -> 未知
                {"track": "insulator", "id": "svc-9999", "status": "verified"},  # 未知
                {"track": "insulator", "id": "svc-0002", "status": "done"},  # 非法状态
                {"track": "insulator", "id": "svc-0001", "status": "pending", "note": "x" * 201},
                {"track": "bad", "id": "svc-0001", "status": "verified"},
                {"track": "insulator", "id": "svc-0001"},  # 缺 status
                "not-an-object",
            ]}
            res = ledger.apply_review_state(payload)
            self.assertEqual(res["applied"], 2)
            self.assertEqual(res["changed"], 2)
            self.assertEqual(res["unchanged"], 0)
            self.assertEqual(res["skipped_unknown"], 2)
            self.assertEqual(res["skipped_invalid"], 5)
            self.assertEqual(res["applied_ids"], ["svc-0001", "svc-0002"])
            self.assertEqual(res["totals"]["verified"], 1)
            self.assertEqual(res["totals"]["flagged"], 1)
            by_id = {x["review_id"]: x for x in ledger.list_items()}
            self.assertEqual(by_id["svc-0001"]["review_status"], "verified")
            self.assertEqual(by_id["svc-0001"]["review_note"], "现场待确认")
            self.assertEqual(by_id["svc-0002"]["review_status"], "flagged")
            self.assertEqual(by_id["svc-0002"]["review_note"], "需复拍")
            # 幂等：相同 payload 第二次只有 2 条匹配，changed=0
            again = ledger.apply_review_state(payload)
            self.assertEqual((again["applied"], again["changed"], again["unchanged"]), (2, 0, 2))
            # 持久化恢复：状态与备注仍在
            reopened = ReviewLedger(store_path=log)
            self.assertEqual({x["review_id"]: x["review_status"] for x in reopened.list_items()},
                             {"svc-0001": "verified", "svc-0002": "flagged"})
            with self.assertRaises(ValueError):
                ledger.apply_review_state({"report": "demo"})
            with self.assertRaises(ValueError):
                ledger.apply_review_state([])
            self.assertEqual(ledger.apply_review_state({"items": []})["applied"], 0)

    def test_select_review_items_filters_search_and_pagination(self):
        items = [
            {"review_id": "svc-0001", "track": "corridor", "review_status": "pending",
             "image": "road_a.jpg", "issue": "目标进入走廊或缓冲区", "detail": "目标 2", "review_note": ""},
            {"review_id": "svc-0002", "track": "insulator", "review_status": "verified",
             "image": "018.jpg", "issue": "检测到绝缘子缺陷候选", "detail": "缺陷候选 2", "review_note": "已核对"},
            {"review_id": "svc-0003", "track": "corridor", "review_status": "flagged",
             "image": "road_b.jpg", "issue": "走廊内未检出目标", "detail": "目标 0", "review_note": "复查"},
        ]
        all_out = select_review_items(items)
        self.assertEqual([x["review_id"] for x in all_out["items"]], ["svc-0003", "svc-0002", "svc-0001"])
        self.assertEqual((all_out["matched"], all_out["returned"]), (3, 3))
        self.assertIsNone(all_out["limit"])
        self.assertEqual(
            [x["review_id"] for x in select_review_items(items, status="verified")["items"]],
            ["svc-0002"],
        )
        self.assertEqual(
            [x["review_id"] for x in select_review_items(items, track="corridor")["items"]],
            ["svc-0003", "svc-0001"],
        )
        self.assertEqual(
            [x["review_id"] for x in select_review_items(items, q=" 绝缘子 ")["items"]],
            ["svc-0002"],
        )
        self.assertEqual(
            [x["review_id"] for x in select_review_items(items, q="ROAD")["items"]],
            ["svc-0003", "svc-0001"],
        )
        self.assertEqual(
            [x["review_id"] for x in select_review_items(items, q="复查")["items"]],
            ["svc-0003"],
        )
        self.assertEqual(
            [x["review_id"] for x in select_review_items(items, track="corridor", status="pending")["items"]],
            ["svc-0001"],
        )
        page = select_review_items(items, limit=1)
        self.assertEqual([x["review_id"] for x in page["items"]], ["svc-0003"])
        self.assertEqual((page["matched"], page["returned"], page["limit"]), (3, 1, 1))
        page2 = select_review_items(items, limit=1, offset=1)
        self.assertEqual([x["review_id"] for x in page2["items"]], ["svc-0002"])
        empty = select_review_items(items, limit=2, offset=9)
        self.assertEqual((empty["items"], empty["matched"], empty["returned"]), ([], 3, 0))
        # 不修改入参
        self.assertEqual(items[0]["review_status"], "pending")
        for kwargs in (
            {"status": "done"}, {"track": "unknown"}, {"limit": 0},
            {"limit": 201}, {"limit": True}, {"offset": -1}, {"q": "x" * 201},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    select_review_items(items, **kwargs)

    def test_export_reviews_csv_columns_bom_and_formula_guard(self):
        items = [
            {"review_id": "svc-0001", "track": "insulator", "review_status": "pending",
             "review_note": "=cmd|' /C calc'!A0", "image": "018.jpg", "level": "critical",
             "issue": "检测到缺陷", "score": 82.0, "metric_label": "缺陷置信度",
             "detail": "缺陷候选 2, 严重 1", "defect_count": 2, "critical_count": 1,
             "weights": "fake.onnx", "inspected_at": "t1", "updated_at": "t2"},
            {"review_id": "svc-0002", "track": "corridor", "review_status": "flagged",
             "review_note": "第一行\n第二行", "image": "road.jpg", "level": "warn",
             "issue": "目标进入走廊", "score": 55.5, "metric_label": "风险分",
             "detail": "目标 1", "event_count": 1, "critical_count": 0,
             "weights": "fake_cor.pt", "inspected_at": "t3", "updated_at": "t4"},
        ]
        text = export_reviews_csv(items)
        self.assertTrue(text.startswith("\ufeff"))
        rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
        self.assertEqual(tuple(rows[0]), CSV_COLUMNS)
        self.assertEqual(len(rows), 3)
        first = dict(zip(CSV_COLUMNS, rows[1]))
        second = dict(zip(CSV_COLUMNS, rows[2]))
        self.assertEqual(first["review_note"], "'=cmd|' /C calc'!A0")
        self.assertEqual(first["issue"], "检测到缺陷")
        self.assertEqual(first["defect_count"], "2")
        self.assertEqual(first["event_count"], "")
        self.assertEqual(second["review_note"], "第一行\n第二行")
        self.assertEqual(second["event_count"], "1")
        self.assertEqual(second["defect_count"], "")
        ledger = ReviewLedger()
        ledger.record(sample_result(), image_name="018.jpg")
        ledger.record(sample_result(defects=0, critical=0, conf=None), image_name="0071.jpg")
        ledger.update("svc-0002", status="flagged", note="复查")
        filtered = ledger.export_csv(status="flagged")
        rows2 = list(csv.reader(io.StringIO(filtered.lstrip("\ufeff"))))
        self.assertEqual(len(rows2), 2)
        self.assertEqual(rows2[1][0], "svc-0002")

    def test_merge_review_state_into_export(self):
        ledger = ReviewLedger()
        ledger.record(sample_result(), image_name="018.jpg")
        ledger.record(sample_result(defects=0, critical=0, conf=None), image_name="0071.jpg")
        ledger.update("svc-0001", status="pending", note="保留备注")
        export = ledger.export(weights="fake.onnx")
        review = {"report": "demo", "items": [
            {"track": "insulator", "id": "svc-0001", "status": "verified"},
            {"track": "insulator", "id": "svc-0002", "status": "flagged", "note": "复查"},
            {"track": "insulator", "id": "svc-9999", "status": "flagged"},
        ]}
        merged, summary = merge_review_state_into_export(export, review, now_iso="2026-12-23T09:00:00+00:00")
        # 原导出对象不被修改
        self.assertEqual(export["totals"]["verified"], 0)
        self.assertEqual(export["review_queue"][1]["review_status"], "pending")
        self.assertEqual(summary["applied"], 2)
        self.assertEqual(summary["changed"], 2)
        self.assertEqual(summary["skipped_unknown"], 1)
        self.assertEqual(merged["report_type"], "service_review_ledger")
        self.assertEqual(merged["generated_at"], "2026-12-23T09:00:00+00:00")
        self.assertEqual(merged["totals"]["verified"], 1)
        self.assertEqual(merged["totals"]["flagged"], 1)
        self.assertEqual(merged["review_import"]["imported_at"], "2026-12-23T09:00:00+00:00")
        self.assertEqual(merged["review_import"]["applied"], 2)
        q = {x["review_id"]: x for x in merged["review_queue"]}
        self.assertEqual(q["svc-0001"]["review_note"], "保留备注")
        self.assertEqual(q["svc-0002"]["review_note"], "复查")
        with self.assertRaises(ValueError):
            merge_review_state_into_export({"report_type": "other"}, review)
        with self.assertRaises(ValueError):
            merge_review_state_into_export({"report_type": "service_review_ledger"}, {"bad": []})

if __name__ == "__main__":
    unittest.main()