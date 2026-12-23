"""轨道 A 走廊服务与双轨共享台账 HTTP 测试（假预测器，不加载权重）。"""
import base64
import json
import threading
import unittest
import urllib.error
import urllib.request

import cv2
import numpy as np

from powerline_inspect.corridor_service import CorridorInspectionService
from powerline_inspect.review_ledger import ReviewLedger
from powerline_inspect.service import InspectionService, ServiceError, create_server

POLYGON = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]


def checkerboard_jpeg(width=800, height=600, cell=20):
    y, x = np.mgrid[0:height, 0:width]
    board = (((x // cell) + (y // cell)) % 2 * 255).astype(np.uint8)
    img = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return buf.tobytes()


class FakeCorridorPredictor:
    def __init__(self, dets):
        self.dets = dets
        self.calls = []

    def __call__(self, image, conf, iou):
        self.calls.append((tuple(image.shape), conf, iou))
        dets = [d for d in self.dets if d["confidence"] >= conf]
        return dets, {"weights": "fake_cor.pt", "imgsz": 960, "conf": conf, "iou": iou}


class FakeInsulatorPredictor:
    def __call__(self, image, conf, iou):
        return [
            {"class_name": "defect", "confidence": 0.82, "bbox": [100, 100, 180, 160]},
            {"class_name": "insulator", "confidence": 0.90, "bbox": [40, 40, 320, 260]},
        ], {"weights": "fake_ins.onnx", "imgsz": 640, "conf": conf, "iou": iou}


COR_DETS = [
    {"class_name": "car", "confidence": 0.90, "bbox": [300, 250, 450, 400]},
    {"class_name": "pedestrian", "confidence": 0.50, "bbox": [100, 100, 140, 180]},
]


class TestCorridorService(unittest.TestCase):
    def test_inspect_normalized_proxy_and_ledger(self):
        pred = FakeCorridorPredictor(COR_DETS)
        ledger = ReviewLedger()
        svc = CorridorInspectionService(pred, weights_name="fake_cor.pt", ledger=ledger)
        out = svc.inspect(checkerboard_jpeg(), corridor_polygon=POLYGON, image_name="dir/road.jpg")
        self.assertEqual(out["track"], "corridor")
        self.assertEqual(out["review_id"], "svc-0001")
        self.assertEqual(out["image_name"], "road.jpg")
        self.assertEqual(out["summary"]["total"], 2)
        self.assertEqual(out["summary"]["counts"], {"critical": 1, "warn": 0, "info": 1})
        self.assertEqual(out["summary"]["max_level"], "critical")
        self.assertEqual(out["corridor"]["mode"], "normalized_proxy")
        self.assertIsNone(out["corridor"]["gsd_cm_per_px"])
        self.assertEqual(out["corridor"]["buffer_px"], round(0.12 * 800, 1))
        first, second = out["events"]
        self.assertEqual(first["class_name"], "car")
        self.assertEqual(first["level"], "critical")
        self.assertEqual(first["risk_score"], 81.0)
        self.assertTrue(first["inside_corridor"])
        self.assertIsNone(first["edge_distance_m"])
        self.assertEqual(second["class_name"], "pedestrian")
        self.assertEqual(second["level"], "info")
        self.assertIsNone(second["edge_distance_m"])
        self.assertTrue(out["human_review_required"])
        self.assertEqual(pred.calls[0][1:], (0.25, 0.7))
        raw = base64.b64decode(out["annotated_image_b64"])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(img)
        self.assertEqual(img.shape[:2], (600, 800))
        item = ledger.list_items()[0]
        self.assertEqual(item["track"], "corridor")
        self.assertEqual(item["id"], "svc-0001")
        self.assertEqual(item["level"], "critical")
        self.assertEqual(item["issue"], "目标进入走廊或缓冲区")
        self.assertEqual(item["score"], 81.0)
        self.assertEqual(item["metric_label"], "风险分")
        self.assertEqual(item["detail"], "目标 2 · 严重 1 · 关注 0 · 提示 1")
        self.assertEqual(item["event_count"], 2)
        self.assertEqual(item["critical_count"], 1)
        self.assertEqual(item["warn_count"], 0)
        self.assertEqual(item["info_count"], 1)
        self.assertNotIn("annotated_image_b64", item)

    def test_inspect_gsd_metric_mode(self):
        svc = CorridorInspectionService(FakeCorridorPredictor(COR_DETS), weights_name="fake_cor.pt")
        out = svc.inspect(
            checkerboard_jpeg(), corridor_polygon=POLYGON,
            gsd_cm_per_px=5.0, buffer_m=8.0,
        )
        self.assertEqual(out["corridor"]["mode"], "metric_gsd")
        self.assertEqual(out["corridor"]["buffer_px"], 160.0)
        self.assertEqual(out["corridor"]["buffer_m"], 8.0)
        self.assertEqual(out["corridor"]["gsd_cm_per_px"], 5.0)
        ped = [e for e in out["events"] if e["class_name"] == "pedestrian"][0]
        self.assertAlmostEqual(ped["edge_distance_m"], 1.0, places=2)
        self.assertEqual(out["operating_point"]["conf"], 0.25)
        self.assertEqual(out["operating_point"]["gsd_cm_per_px"], 5.0)

    def test_inspect_validation_errors(self):
        img = checkerboard_jpeg()
        small = CorridorInspectionService(FakeCorridorPredictor([]), max_upload_bytes=64)
        size_cases = [
            (b"", POLYGON, 400, "empty_image"),
            (b"x" * 128, POLYGON, 413, "payload_too_large"),
        ]
        for data, poly, status, code in size_cases:
            with self.subTest(code=code):
                with self.assertRaises(ServiceError) as ctx:
                    small.inspect(data, corridor_polygon=poly)
                self.assertEqual((ctx.exception.status, ctx.exception.code), (status, code))
        svc = CorridorInspectionService(FakeCorridorPredictor([]))
        cases = [
            (b"not an image", POLYGON, {}, 400, "invalid_image"),
            (img, [[0.1, 0.1], [0.2, 0.2]], {}, 400, "invalid_corridor"),
            (img, [[0.1, 1.5], [0.2, 0.2], [0.5, 0.5]], {}, 400, "invalid_corridor"),
            (img, [[0.1, 0.1], [0.2, "x"], [0.5, 0.5]], {}, 400, "invalid_corridor"),
            (img, POLYGON, {"conf": 0}, 400, "invalid_conf"),
            (img, POLYGON, {"conf": "abc"}, 400, "invalid_conf"),
            (img, POLYGON, {"gsd_cm_per_px": 0}, 400, "invalid_gsd"),
            (img, POLYGON, {"gsd_cm_per_px": "x"}, 400, "invalid_gsd"),
            (img, POLYGON, {"buffer_m": 0}, 400, "invalid_buffer"),
            (img, POLYGON, {"buffer_ratio": -1}, 400, "invalid_buffer"),
        ]
        for data, poly, kwargs, status, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(ServiceError) as ctx:
                    svc.inspect(data, corridor_polygon=poly, **kwargs)
                self.assertEqual((ctx.exception.status, ctx.exception.code), (status, code))

        svc2 = CorridorInspectionService(FakeCorridorPredictor(COR_DETS))
        b64 = base64.b64encode(img).decode("ascii")
        payload_cases = [
            ("not dict", "invalid_json"),
            ({}, "empty_image"),
            ({"image_b64": "", "corridor_polygon": POLYGON}, "empty_image"),
            ({"image_b64": "!!!notbase64", "corridor_polygon": POLYGON}, "invalid_image_b64"),
            ({"image_b64": b64}, "invalid_corridor"),
            ({"image_b64": b64, "corridor_polygon": POLYGON, "conf": "x"}, "invalid_conf"),
        ]
        for payload, code in payload_cases:
            with self.subTest(payload_code=code):
                with self.assertRaises(ServiceError) as ctx:
                    svc2.inspect_payload(payload)
                self.assertEqual(ctx.exception.code, code)
        out = svc2.inspect_payload({
            "image_b64": "data:image/jpeg;base64," + b64,
            "corridor_polygon": POLYGON,
            "gsd_cm_per_px": 5.0,
            "buffer_m": 8.0,
            "name": "road.jpg",
        })
        self.assertEqual(out["corridor"]["mode"], "metric_gsd")
        self.assertEqual(out["image_name"], "road.jpg")


class TestUnifiedServiceHTTP(unittest.TestCase):
    def make_server(self, with_corridor=True):
        ledger = ReviewLedger()
        ins_service = InspectionService(
            FakeInsulatorPredictor(), weights_name="fake_ins.onnx", ledger=ledger,
            max_upload_bytes=1024 * 1024,
        )
        cor_service = None
        if with_corridor:
            cor_service = CorridorInspectionService(
                FakeCorridorPredictor(COR_DETS), weights_name="fake_cor.pt", ledger=ledger,
            )
        server = create_server("127.0.0.1", 0, ins_service, corridor_service=cor_service)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(timeout=2)))
        return port, ledger

    def test_corridor_http_and_shared_ledger(self):
        port, ledger = self.make_server(with_corridor=True)
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/health", timeout=5) as r:
            health = json.loads(r.read())
        self.assertTrue(health["corridor_enabled"])
        self.assertEqual(health["corridor_weights"], "fake_cor.pt")
        self.assertEqual(health["endpoints"]["corridor_inspect"], "POST /api/corridor/inspect")
        with urllib.request.urlopen(base + "/corridor", timeout=5) as r:
            page = r.read().decode("utf-8")
        self.assertIn("走廊外部隐患", page)
        self.assertIn("/api/corridor/inspect", page)
        self.assertNotIn("http://", page.replace("http://127.0.0.1", ""))
        with urllib.request.urlopen(base + "/", timeout=5) as r:
            home = r.read().decode("utf-8")
        self.assertIn('href="/corridor"', home)

        payload = {
            "image_b64": base64.b64encode(checkerboard_jpeg()).decode("ascii"),
            "corridor_polygon": POLYGON,
            "gsd_cm_per_px": 5.0,
            "buffer_m": 8.0,
            "name": "road.jpg",
        }
        req = urllib.request.Request(
            base + "/api/corridor/inspect", data=json.dumps(payload).encode("utf-8"),
            method="POST", headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.loads(r.read())
        self.assertEqual(r.status, 200)
        self.assertEqual(out["track"], "corridor")
        self.assertEqual(out["review_id"], "svc-0001")
        self.assertEqual(out["summary"]["counts"]["critical"], 1)
        self.assertIn("annotated_image_b64", out)

        req = urllib.request.Request(
            base + "/api/inspect?name=018.jpg", data=checkerboard_jpeg(),
            method="POST", headers={"Content-Type": "image/jpeg"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            ins = json.loads(r.read())
        self.assertEqual(ins["review_id"], "svc-0002")

        with urllib.request.urlopen(base + "/api/reviews", timeout=5) as r:
            reviews = json.loads(r.read())
        self.assertEqual(reviews["totals"]["items"], 2)
        self.assertEqual(reviews["totals"]["corridor_items"], 1)
        self.assertEqual(reviews["totals"]["insulator_items"], 1)
        self.assertEqual(reviews["totals"]["corridor_with_target"], 1)
        self.assertEqual(reviews["totals"]["with_defect"], 1)
        self.assertEqual(reviews["totals"]["critical"], 2)
        self.assertEqual([x["track"] for x in reviews["items"]], ["insulator", "corridor"])

        req = urllib.request.Request(
            base + "/api/reviews/svc-0001/status",
            data=json.dumps({"status": "flagged", "note": "需现场复核"}).encode("utf-8"),
            method="POST", headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            updated = json.loads(r.read())
        self.assertEqual(updated["review_status"], "flagged")
        self.assertEqual(updated["review_note"], "需现场复核")

        with urllib.request.urlopen(base + "/api/reviews/export", timeout=5) as r:
            exported = json.loads(r.read())
        self.assertEqual(exported["source"]["tracks"], {
            "insulator": "fake_ins.onnx", "corridor": "fake_cor.pt",
        })
        self.assertEqual(exported["totals"]["flagged"], 1)
        self.assertEqual({x["track"] for x in exported["review_queue"]}, {"insulator", "corridor"})

    def test_corridor_disabled_and_http_errors(self):
        port, _ = self.make_server(with_corridor=False)
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/health", timeout=5) as r:
            health = json.loads(r.read())
        self.assertFalse(health["corridor_enabled"])
        self.assertNotIn("corridor_inspect", health["endpoints"])
        payload = {"image_b64": base64.b64encode(checkerboard_jpeg()).decode("ascii"), "corridor_polygon": POLYGON}
        cases = [
            ("GET", "/corridor", None, None, 503, "track_disabled"),
            ("POST", "/api/corridor/inspect", json.dumps(payload).encode(), "application/json", 503, "track_disabled"),
        ]
        for method, path, data, ctype, status, code in cases:
            with self.subTest(path=path):
                req = urllib.request.Request(base + path, data=data, method=method)
                if ctype:
                    req.add_header("Content-Type", ctype)
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, status)
                self.assertEqual(json.loads(ctx.exception.read())["error"], code)

        port2, _ = self.make_server(with_corridor=True)
        base2 = f"http://127.0.0.1:{port2}"
        err_cases = [
            (b"{}", "text/plain", 415, "unsupported_media_type"),
            (b"{not json", "application/json", 400, "invalid_json"),
            (json.dumps({"image_b64": payload["image_b64"]}).encode(), "application/json", 400, "invalid_corridor"),
        ]
        for data, ctype, status, code in err_cases:
            with self.subTest(code=code):
                req = urllib.request.Request(
                    base2 + "/api/corridor/inspect", data=data, method="POST",
                    headers={"Content-Type": ctype},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, status)
                self.assertEqual(json.loads(ctx.exception.read())["error"], code)


if __name__ == "__main__":
    unittest.main()