"""本地 HTTP 推理服务单测（使用假预测器，不加载权重）。"""
import base64
import json
import threading
import unittest
import urllib.error
import urllib.request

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
        self.assertEqual(data["review_items"], 0)
        self.assertIn("reviews", data["endpoints"])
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

    def test_unknown_path(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(self.url("/nope"), timeout=5)
        self.assertEqual(ctx.exception.code, 404)


if __name__ == "__main__":
    unittest.main()