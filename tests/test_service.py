"""本地 HTTP 推理服务单测（使用假预测器，不加载权重）。"""
import base64
import csv
import io
import json
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import cv2
import numpy as np

from powerline_inspect.service import (
    InspectionService,
    ServiceError,
    create_server,
)


def checkerboard_jpeg(width=800, height=600, cell=20):
    y, x = np.mgrid[0:height, 0:width]
    board = (((x // cell) + (y // cell)) % 2 * 255).astype(np.uint8)
    img = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return buf.tobytes()


def solid_jpeg(value=0, width=800, height=600):
    img = np.full((height, width, 3), value, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return buf.tobytes()


def make_zip(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


class BrightnessPredictor:
    """亮图返回 1 个 defect，暗图只返回 insulator，用来区分缺陷/正常批量汇总。"""

    def __call__(self, image, conf, iou):
        dets = [{"class_name": "insulator", "confidence": 0.90, "bbox": [20, 20, 300, 260]}]
        if float(image.mean()) > 40:
            dets.append({"class_name": "defect", "confidence": 0.82, "bbox": [100, 100, 180, 160]})
        return dets, {"weights": "fake.onnx", "imgsz": 640, "conf": conf, "iou": iou}


class FakePredictor:
    def __init__(self, dets):
        self.dets = dets
        self.calls = []

    def __call__(self, image, conf, iou):
        self.calls.append((tuple(image.shape), conf, iou))
        dets = [d for d in self.dets if d["confidence"] >= conf]
        return dets, {"weights": "fake.onnx", "imgsz": 640, "conf": conf, "iou": iou}


class TestInspectionService(unittest.TestCase):
    def test_inspect_success_and_annotated_image(self):
        pred = FakePredictor([
            {"class_name": "defect", "confidence": 0.82, "bbox": [100, 100, 180, 160]},
            {"class_name": "insulator", "confidence": 0.90, "bbox": [40, 40, 320, 260]},
        ])
        svc = InspectionService(pred, weights_name="fake.onnx")
        out = svc.inspect(checkerboard_jpeg())
        self.assertEqual(out["summary"]["defect_count"], 1)
        self.assertEqual(out["summary"]["critical_count"], 1)
        self.assertEqual(out["summary"]["max_level"], "critical")
        self.assertEqual(out["summary"]["insulator_count"], 1)
        self.assertEqual(out["image_quality"]["status"], "ok")
        self.assertTrue(out["human_review_required"])
        self.assertEqual(out["operating_point"], {"conf": 0.35, "critical_conf": 0.5})
        self.assertEqual(pred.calls[0][1:], (0.35, 0.7))
        raw = base64.b64decode(out["annotated_image_b64"])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(img)
        self.assertEqual(img.shape[:2], (600, 800))

    def test_conf_filtering(self):
        pred = FakePredictor([
            {"class_name": "defect", "confidence": 0.44, "bbox": [100, 100, 180, 160]},
        ])
        svc = InspectionService(pred, weights_name="fake.onnx")
        out = svc.inspect(checkerboard_jpeg(), conf=0.35, critical_conf=0.50)
        self.assertEqual(out["summary"]["max_level"], "warn")
        out2 = svc.inspect(checkerboard_jpeg(), conf=0.50, critical_conf=0.50)
        self.assertEqual(out2["summary"]["defect_count"], 0)
        self.assertEqual(out2["summary"]["max_level"], "none")

    def test_service_errors(self):
        svc = InspectionService(FakePredictor([]), max_upload_bytes=32)
        cases = [
            (b"", 400, "empty_image"),
            (b"x" * 64, 413, "payload_too_large"),
        ]
        for data, status, code in cases:
            with self.assertRaises(ServiceError) as ctx:
                svc.inspect(data)
            self.assertEqual(ctx.exception.status, status)
            self.assertEqual(ctx.exception.code, code)
        svc2 = InspectionService(FakePredictor([]))
        with self.assertRaises(ServiceError) as ctx:
            svc2.inspect(b"not-an-image")
        self.assertEqual((ctx.exception.status, ctx.exception.code), (400, "invalid_image"))
        with self.assertRaises(ServiceError) as ctx:
            svc2.inspect(checkerboard_jpeg(), conf=1.2)
        self.assertEqual(ctx.exception.code, "invalid_conf")
        with self.assertRaises(ServiceError) as ctx:
            svc2.inspect(checkerboard_jpeg(), conf=0.6, critical_conf=0.5)
        self.assertEqual(ctx.exception.code, "invalid_critical_conf")


class TestBatchInspectionService(unittest.TestCase):
    def test_batch_zip_mixed_entries(self):
        svc = InspectionService(BrightnessPredictor(), weights_name="fake.onnx")
        archive = make_zip({
            "batch/018.jpg": checkerboard_jpeg(),
            "batch/0071.jpg": solid_jpeg(0),
            "notes.txt": b"ignore me",
            "__MACOSX/._018.jpg": checkerboard_jpeg(),
            ".hidden.jpg": checkerboard_jpeg(),
            "broken.jpg": b"not an image",
        })
        out = svc.inspect_batch_zip(archive, conf=0.35)
        self.assertEqual([x["image"] for x in out["items"]], ["0071.jpg", "018.jpg", "broken.jpg"])
        self.assertEqual(out["totals"], {
            "images": 3, "processed": 2, "failed": 1,
            "with_defect": 1, "critical": 1, "normal": 1, "annotated_files": 0,
        })
        by_name = {x["image"]: x for x in out["items"]}
        self.assertTrue(by_name["018.jpg"]["ok"])
        self.assertEqual(by_name["018.jpg"]["review_id"], "svc-0002")
        self.assertEqual(by_name["018.jpg"]["summary"]["max_level"], "critical")
        self.assertEqual(by_name["0071.jpg"]["review_id"], "svc-0001")
        self.assertEqual(by_name["0071.jpg"]["summary"]["max_level"], "none")
        self.assertFalse(by_name["broken.jpg"]["ok"])
        self.assertEqual(by_name["broken.jpg"]["error"], "invalid_image")
        self.assertNotIn("annotated_zip_b64", out)
        reviews = svc.ledger.list_items()
        self.assertEqual([x["image"] for x in reviews], ["018.jpg", "0071.jpg"])
        self.assertTrue(out["human_review_required"])

    def test_batch_include_annotated_zip(self):
        svc = InspectionService(BrightnessPredictor(), weights_name="fake.onnx")
        archive = make_zip({
            "018.jpg": checkerboard_jpeg(),
            "0071.jpg": solid_jpeg(0),
        })
        out = svc.inspect_batch_zip(archive, include_annotated=True)
        self.assertEqual(out["totals"]["annotated_files"], 2)
        raw = base64.b64decode(out["annotated_zip_b64"])
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            names = sorted(zf.namelist())
            self.assertEqual(names, ["0071_annotated.jpg", "018_annotated.jpg"])
            img = cv2.imdecode(np.frombuffer(zf.read("018_annotated.jpg"), np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(img)
            self.assertEqual(img.shape[:2], (600, 800))

    def test_batch_limits_and_errors(self):
        archive = make_zip({"018.jpg": checkerboard_jpeg(), "0071.jpg": solid_jpeg(0)})
        svc = InspectionService(BrightnessPredictor(), weights_name="fake.onnx")
        cases = [
            (b"not a zip", 400, "invalid_zip"),
            (make_zip({"notes.txt": b"x"}), 400, "empty_zip"),
            (b"", 400, "empty_zip"),
        ]
        for data, status, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(ServiceError) as ctx:
                    svc.inspect_batch_zip(data)
                self.assertEqual((ctx.exception.status, ctx.exception.code), (status, code))
        with self.assertRaises(ServiceError) as ctx:
            svc.inspect_batch_zip(archive, conf=1.5)
        self.assertEqual(ctx.exception.code, "invalid_conf")
        small_images = InspectionService(BrightnessPredictor(), max_batch_images=1)
        with self.assertRaises(ServiceError) as ctx:
            small_images.inspect_batch_zip(archive)
        self.assertEqual((ctx.exception.status, ctx.exception.code), (413, "too_many_images"))
        small_zip = InspectionService(BrightnessPredictor(), max_batch_upload_bytes=10)
        with self.assertRaises(ServiceError) as ctx:
            small_zip.inspect_batch_zip(archive)
        self.assertEqual((ctx.exception.status, ctx.exception.code), (413, "payload_too_large"))
        small_uncompressed = InspectionService(BrightnessPredictor(), max_batch_uncompressed_bytes=10)
        with self.assertRaises(ServiceError) as ctx:
            small_uncompressed.inspect_batch_zip(make_zip({"018.jpg": checkerboard_jpeg()}))
        self.assertEqual((ctx.exception.status, ctx.exception.code), (413, "zip_too_large"))
        tiny_image = InspectionService(BrightnessPredictor(), max_upload_bytes=10)
        out = tiny_image.inspect_batch_zip(make_zip({"018.jpg": checkerboard_jpeg()}))
        self.assertEqual(out["totals"], {
            "images": 1, "processed": 0, "failed": 1,
            "with_defect": 0, "critical": 0, "normal": 0, "annotated_files": 0,
        })
        self.assertEqual(out["items"][0]["error"], "payload_too_large")
        self.assertEqual(tiny_image.ledger.totals()["items"], 0)


class TestServiceHTTP(unittest.TestCase):
    def setUp(self):
        self.service = InspectionService(
            FakePredictor([
                {"class_name": "defect", "confidence": 0.80, "bbox": [100, 100, 180, 160]},
            ]),
            weights_name="fake.onnx", max_upload_bytes=1024 * 1024,
        )
        self.server = create_server("127.0.0.1", 0, self.service)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def test_health_and_page(self):
        with urllib.request.urlopen(self.url("/health"), timeout=5) as r:
            data = json.loads(r.read())
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["weights"], "fake.onnx")
        self.assertIn("/api/inspect", data["endpoints"]["inspect"])
        with urllib.request.urlopen(self.url("/"), timeout=5) as r:
            page = r.read().decode("utf-8")
        self.assertIn("绝缘子缺陷检测", page)
        self.assertIn("/api/inspect", page)
        self.assertIn("/api/reviews", page)
        self.assertIn("导出复核 JSON", page)
        self.assertIn("导入复核 JSON", page)
        self.assertIn("/api/reviews/import", page)
        self.assertEqual(data["review_items"], 0)
        self.assertIn("reviews", data["endpoints"])
        self.assertIn("review_import", data["endpoints"])
        self.assertIn("review_export_csv", data["endpoints"])
        self.assertIn("导出筛选 CSV", page)
        self.assertNotIn("http://", page.replace("http://127.0.0.1", ""))

    def test_inspect_http_and_errors(self):
        body = checkerboard_jpeg()
        req = urllib.request.Request(
            self.url("/api/inspect?conf=0.35&name=018.jpg"),
            data=body, method="POST",
            headers={"Content-Type": "image/jpeg"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.loads(r.read())
        self.assertEqual(r.status, 200)
        self.assertEqual(out["summary"]["defect_count"], 1)
        self.assertIn("annotated_image_b64", out)
        self.assertEqual(out["review_id"], "svc-0001")
        self.assertEqual(out["image_name"], "018.jpg")

        for path, payload, status, code in [
            ("/api/inspect", b"bad", 400, "invalid_image"),
            ("/api/inspect?conf=abc", body, 400, "invalid_query"),
            ("/api/inspect?conf=0.6&critical_conf=0.5", body, 400, "invalid_critical_conf"),
        ]:
            req = urllib.request.Request(
                self.url(path), data=payload, method="POST",
                headers={"Content-Type": "image/jpeg"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, status)
            err = json.loads(ctx.exception.read())
            self.assertEqual(err["error"], code)

    def post_status(self, review_id, payload, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url(f"/api/reviews/{review_id}/status"),
            data=body, method="POST",
            headers={"Content-Type": content_type},
        )
        return urllib.request.urlopen(req, timeout=5)

    def test_review_ledger_http_flow(self):
        req = urllib.request.Request(
            self.url("/api/inspect?conf=0.35&name=018.jpg"),
            data=checkerboard_jpeg(), method="POST",
            headers={"Content-Type": "image/jpeg"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.loads(r.read())
        self.assertEqual(out["review_id"], "svc-0001")

        with urllib.request.urlopen(self.url("/api/reviews"), timeout=5) as r:
            data = json.loads(r.read())
        self.assertEqual(data["totals"]["items"], 1)
        self.assertEqual(data["totals"]["pending"], 1)
        self.assertEqual(data["items"][0]["image"], "018.jpg")
        self.assertNotIn("annotated_image_b64", data["items"][0])

        with self.post_status("svc-0001", {"status": "verified", "note": "人工确认缺陷"}) as r:
            updated = json.loads(r.read())
        self.assertEqual(r.status, 200)
        self.assertEqual(updated["review_status"], "verified")
        self.assertEqual(updated["review_note"], "人工确认缺陷")

        with urllib.request.urlopen(self.url("/api/reviews/export"), timeout=5) as r:
            exported = json.loads(r.read())
            self.assertIn("attachment", r.headers.get("Content-Disposition", ""))
        self.assertEqual(exported["report_type"], "service_review_ledger")
        self.assertEqual(exported["totals"]["verified"], 1)
        self.assertEqual(exported["totals"]["critical"], 1)
        self.assertEqual(exported["review_queue"][0]["review_status"], "verified")

        with urllib.request.urlopen(self.url("/health"), timeout=5) as r:
            health = json.loads(r.read())
        self.assertEqual(health["review_items"], 1)

    def test_review_status_http_errors(self):
        req = urllib.request.Request(
            self.url("/api/inspect"), data=checkerboard_jpeg(), method="POST",
            headers={"Content-Type": "image/jpeg"},
        )
        urllib.request.urlopen(req, timeout=10).read()
        cases = [
            ("svc-9999", {"status": "verified"}, "application/json", 404, "review_not_found"),
            ("svc-0001", {"status": "verified"}, "text/plain", 415, "unsupported_media_type"),
            ("svc-0001", b"{", "application/json", 400, "invalid_json"),
            ("svc-0001", {"note": "x"}, "application/json", 400, "invalid_review_status"),
            ("svc-0001", {"status": "done"}, "application/json", 400, "invalid_review_status"),
            ("svc-0001", {"status": "pending", "note": "x" * 201}, "application/json", 400, "invalid_note"),
        ]
        for rid, payload, ctype, status, code in cases:
            with self.subTest(code=code, status=status):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    self.post_status(rid, payload, content_type=ctype).read()
                self.assertEqual(ctx.exception.code, status)
                err = json.loads(ctx.exception.read())
                self.assertEqual(err["error"], code)

    def post_import(self, payload, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url("/api/reviews/import"), data=body, method="POST",
            headers={"Content-Type": content_type},
        )
        return urllib.request.urlopen(req, timeout=5)

    def test_review_import_http_flow(self):
        for name in ("018.jpg", "0071.jpg"):
            req = urllib.request.Request(
                self.url(f"/api/inspect?conf=0.35&name={name}"),
                data=checkerboard_jpeg(), method="POST",
                headers={"Content-Type": "image/jpeg"},
            )
            urllib.request.urlopen(req, timeout=10).read()
        # 先给 svc-0001 写一条备注，导入时缺省 note 应保留
        with self.post_status("svc-0001", {"status": "pending", "note": "人工备注"}) as r:
            self.assertEqual(r.status, 200)
        payload = {"report": "demo_sortie", "exported_at": "2026-12-23T09:00:00Z", "items": [
            {"track": "insulator", "id": "svc-0001", "origin": "service", "status": "verified"},
            {"track": "insulator", "id": "svc-0002", "origin": "service", "status": "flagged"},
            {"track": "insulator", "id": "svc-9999", "origin": "service", "status": "flagged"},
            {"track": "insulator", "id": "svc-0001", "origin": "service", "status": "bad"},
        ]}
        with self.post_import(payload) as r:
            out = json.loads(r.read())
        self.assertEqual(r.status, 200)
        self.assertEqual(out["applied"], 2)
        self.assertEqual(out["changed"], 2)
        self.assertEqual(out["skipped_unknown"], 1)
        self.assertEqual(out["skipped_invalid"], 1)
        self.assertEqual(out["totals"]["verified"], 1)
        self.assertEqual(out["totals"]["flagged"], 1)
        self.assertEqual(out["totals"]["pending"], 0)
        with urllib.request.urlopen(self.url("/api/reviews"), timeout=5) as r:
            listing = json.loads(r.read())
        by_id = {x["review_id"]: x for x in listing["items"]}
        self.assertEqual(by_id["svc-0001"]["review_status"], "verified")
        self.assertEqual(by_id["svc-0001"]["review_note"], "人工备注")
        self.assertEqual(by_id["svc-0002"]["review_status"], "flagged")
        # 幂等重复导入：applied 2 / changed 0
        with self.post_import(payload) as r:
            again = json.loads(r.read())
        self.assertEqual((again["applied"], again["changed"], again["unchanged"]), (2, 0, 2))
        with urllib.request.urlopen(self.url("/api/reviews/export"), timeout=5) as r:
            exported = json.loads(r.read())
        self.assertEqual(exported["totals"]["verified"], 1)
        self.assertEqual(exported["totals"]["flagged"], 1)

    def test_review_import_http_errors(self):
        req = urllib.request.Request(
            self.url("/api/inspect?name=018.jpg"), data=checkerboard_jpeg(),
            method="POST", headers={"Content-Type": "image/jpeg"},
        )
        urllib.request.urlopen(req, timeout=10).read()
        cases = [
            ({"items": []}, "text/plain", 415, "unsupported_media_type"),
            (b"{", "application/json", 400, "invalid_json"),
            ({"report": "x"}, "application/json", 400, "invalid_review_import"),
            ({"items": "bad"}, "application/json", 400, "invalid_review_import"),
            ([], "application/json", 400, "invalid_review_import"),
        ]
        for payload, ctype, status, code in cases:
            with self.subTest(code=code, status=status):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    self.post_import(payload, content_type=ctype).read()
                self.assertEqual(ctx.exception.code, status)
                err = json.loads(ctx.exception.read())
                self.assertEqual(err["error"], code)
        big = json.dumps({"items": [{"id": "svc-0001", "status": "verified", "note": "x" * 100}] * 3000}).encode()
        req = urllib.request.Request(
            self.url("/api/reviews/import"), data=big, method="POST",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5).read()
        self.assertEqual(ctx.exception.code, 413)
        self.assertEqual(json.loads(ctx.exception.read())["error"], "payload_too_large")

    def test_batch_http_flow(self):
        archive = make_zip({"018.jpg": checkerboard_jpeg(), "0071.jpg": checkerboard_jpeg()})
        req = urllib.request.Request(
            self.url("/api/inspect_batch?conf=0.35"),
            data=archive, method="POST",
            headers={"Content-Type": "application/zip"},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            out = json.loads(r.read())
        self.assertEqual(r.status, 200)
        self.assertEqual(out["totals"]["images"], 2)
        self.assertEqual(out["totals"]["processed"], 2)
        self.assertEqual(out["totals"]["with_defect"], 2)
        self.assertEqual([x["review_id"] for x in out["items"]], ["svc-0001", "svc-0002"])
        with urllib.request.urlopen(self.url("/api/reviews"), timeout=5) as r:
            reviews = json.loads(r.read())
        self.assertEqual(reviews["totals"]["items"], 2)

        req = urllib.request.Request(
            self.url("/api/inspect_batch?include_annotated=1"),
            data=make_zip({"018.jpg": checkerboard_jpeg()}), method="POST",
            headers={"Content-Type": "application/zip"},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            out = json.loads(r.read())
        self.assertEqual(out["totals"]["annotated_files"], 1)
        self.assertIn("annotated_zip_b64", out)
        with urllib.request.urlopen(self.url("/health"), timeout=5) as r:
            health = json.loads(r.read())
        self.assertIn("inspect_batch", health["endpoints"])
        self.assertEqual(health["max_batch_images"], 50)

    def test_batch_http_errors(self):
        archive = make_zip({"018.jpg": checkerboard_jpeg()})
        cases = [
            ("/api/inspect_batch", archive, "text/plain", 415, "unsupported_media_type"),
            ("/api/inspect_batch", b"not a zip", "application/zip", 400, "invalid_zip"),
            ("/api/inspect_batch", make_zip({"readme.txt": b"x"}), "application/zip", 400, "empty_zip"),
            ("/api/inspect_batch?conf=abc", archive, "application/zip", 400, "invalid_query"),
            ("/api/inspect_batch?conf=0.6&critical_conf=0.5", archive, "application/zip", 400, "invalid_critical_conf"),
        ]
        for path, payload, ctype, status, code in cases:
            with self.subTest(path=path, code=code):
                req = urllib.request.Request(
                    self.url(path), data=payload, method="POST",
                    headers={"Content-Type": ctype},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, status)
                self.assertEqual(json.loads(ctx.exception.read())["error"], code)

    def _seed_reviews_for_query(self):
        for name in ("road_a.jpg", "018.jpg", "road_b.jpg"):
            req = urllib.request.Request(
                self.url("/api/inspect?conf=0.35&name=" + urllib.parse.quote(name)),
                data=checkerboard_jpeg(), method="POST",
                headers={"Content-Type": "image/jpeg"},
            )
            urllib.request.urlopen(req, timeout=10).read()
        with self.post_status("svc-0001", {"status": "verified", "note": "人工确认缺陷"}) as r:
            r.read()
        with self.post_status("svc-0002", {"status": "flagged", "note": "复查"}) as r:
            r.read()

    def test_reviews_filter_search_pagination_http(self):
        self._seed_reviews_for_query()
        with urllib.request.urlopen(self.url("/"), timeout=5) as r:
            page = r.read().decode("utf-8")
        for needle in (
            'id="filter-status"', 'id="filter-track"', 'id="filter-q"',
            'id="filter-btn"', 'id="filter-reset"', 'id="export-csv-btn"',
            "/api/reviews/export.csv",
        ):
            self.assertIn(needle, page)

        with urllib.request.urlopen(self.url("/api/reviews?status=verified"), timeout=5) as r:
            data = json.loads(r.read())
        self.assertEqual([x["review_id"] for x in data["items"]], ["svc-0001"])
        self.assertEqual(data["selection"]["matched"], 1)
        self.assertEqual(data["selection"]["filters"], {"status": "verified", "track": None, "q": ""})
        self.assertEqual(data["totals"]["items"], 3)
        self.assertEqual(data["totals"]["verified"], 1)

        with urllib.request.urlopen(self.url("/api/reviews?track=insulator&q=" + urllib.parse.quote("复查")), timeout=5) as r:
            data = json.loads(r.read())
        self.assertEqual([x["review_id"] for x in data["items"]], ["svc-0002"])
        self.assertEqual(data["selection"]["matched"], 1)

        with urllib.request.urlopen(self.url("/api/reviews?q=018"), timeout=5) as r:
            data = json.loads(r.read())
        self.assertEqual([x["review_id"] for x in data["items"]], ["svc-0002"])

        with urllib.request.urlopen(self.url("/api/reviews?limit=2&offset=1"), timeout=5) as r:
            data = json.loads(r.read())
        self.assertEqual([x["review_id"] for x in data["items"]], ["svc-0002", "svc-0001"])
        self.assertEqual((data["selection"]["matched"], data["selection"]["returned"]), (3, 2))
        self.assertEqual((data["selection"]["limit"], data["selection"]["offset"]), (2, 1))

        with urllib.request.urlopen(self.url("/api/reviews?status=flagged&track=corridor"), timeout=5) as r:
            data = json.loads(r.read())
        self.assertEqual(data["items"], [])
        self.assertEqual(data["selection"]["matched"], 0)
        self.assertEqual(data["totals"]["items"], 3)

    def test_reviews_export_csv_http(self):
        self._seed_reviews_for_query()
        with self.post_status("svc-0001", {"status": "verified", "note": "=2+3"}) as r:
            r.read()
        with urllib.request.urlopen(self.url("/api/reviews/export.csv?status=verified"), timeout=5) as r:
            self.assertEqual(r.status, 200)
            self.assertTrue(r.headers.get("Content-Type", "").startswith("text/csv"))
            self.assertIn("service_reviews.csv", r.headers.get("Content-Disposition", ""))
            raw = r.read()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8").lstrip("\ufeff"))))
        self.assertEqual(rows[0][0], "review_id")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][0], "svc-0001")
        self.assertEqual(rows[1][2], "verified")
        self.assertEqual(rows[1][3], "'=2+3")

        with urllib.request.urlopen(
            self.url("/api/reviews/export.csv?track=insulator&q=" + urllib.parse.quote("复查")),
            timeout=5,
        ) as r:
            raw2 = r.read()
        rows2 = list(csv.reader(io.StringIO(raw2.decode("utf-8").lstrip("\ufeff"))))
        self.assertEqual(len(rows2), 2)
        self.assertEqual(rows2[1][0], "svc-0002")
        self.assertEqual(rows2[1][3], "复查")
        # 未筛选导出应包含全部 3 条
        with urllib.request.urlopen(self.url("/api/reviews/export.csv"), timeout=5) as r:
            rows3 = list(csv.reader(io.StringIO(r.read().decode("utf-8").lstrip("\ufeff"))))
        self.assertEqual(len(rows3), 4)

    def test_reviews_query_validation_http(self):
        self._seed_reviews_for_query()
        cases = [
            ("/api/reviews?status=done", 400, "invalid_review_status"),
            ("/api/reviews?track=unknown", 400, "invalid_query"),
            ("/api/reviews?limit=0", 400, "invalid_query"),
            ("/api/reviews?limit=201", 400, "invalid_query"),
            ("/api/reviews?limit=abc", 400, "invalid_query"),
            ("/api/reviews?offset=-1", 400, "invalid_query"),
            ("/api/reviews?offset=abc", 400, "invalid_query"),
            ("/api/reviews?q=" + "x" * 201, 400, "invalid_query"),
            ("/api/reviews/export.csv?status=done", 400, "invalid_review_status"),
            ("/api/reviews/export.csv?track=unknown", 400, "invalid_query"),
        ]
        for path, status, code in cases:
            with self.subTest(path=path[:60]):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(self.url(path), timeout=5)
                self.assertEqual(ctx.exception.code, status)
                self.assertEqual(json.loads(ctx.exception.read())["error"], code)

    def test_unknown_path(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(self.url("/nope"), timeout=5)
        self.assertEqual(ctx.exception.code, 404)


if __name__ == "__main__":
    unittest.main()