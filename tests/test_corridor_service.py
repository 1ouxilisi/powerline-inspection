"""轨道 A 走廊服务与双轨共享台账 HTTP 测试（假预测器，不加载权重）。"""
import base64
import io
import json
import threading
import unittest
import urllib.error
import urllib.request
import urllib.parse
import zipfile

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


def make_zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files:
            zf.writestr(name, data)
    return buf.getvalue()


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


class TestCorridorBatchZip(unittest.TestCase):
    def test_inspect_batch_zip_success_and_failures(self):
        img = checkerboard_jpeg()
        ledger = ReviewLedger()
        svc = CorridorInspectionService(
            FakeCorridorPredictor(COR_DETS), weights_name="fake_cor.pt", ledger=ledger,
        )
        data = make_zip([
            ("frames/a.jpg", img),
            ("b.jpg", img),
            ("broken.jpg", b"not an image"),
            ("notes.txt", b"ignore me"),
            ("__MACOSX/._a.jpg", img),
        ])
        out = svc.inspect_batch_zip(
            data, corridor_polygon=POLYGON, gsd_cm_per_px=5.0, buffer_m=8.0,
            include_annotated=True,
        )
        self.assertEqual(out["track"], "corridor")
        self.assertEqual(out["corridor"]["mode"], "metric_gsd")
        t = out["totals"]
        self.assertEqual(
            (t["images"], t["processed"], t["failed"], t["with_target"], t["critical"], t["no_target"]),
            (3, 2, 1, 2, 2, 0),
        )
        self.assertEqual(
            (t["events"], t["events_critical"], t["events_warn"], t["events_info"], t["annotated_files"]),
            (4, 2, 0, 2, 2),
        )
        by_name = {x["image"]: x for x in out["items"]}
        self.assertEqual(set(by_name), {"a.jpg", "b.jpg", "broken.jpg"})
        self.assertTrue(by_name["a.jpg"]["ok"])
        self.assertEqual(by_name["a.jpg"]["summary"]["counts"]["critical"], 1)
        self.assertEqual(by_name["a.jpg"]["corridor"]["buffer_px"], 160.0)
        self.assertEqual(by_name["broken.jpg"]["error"], "invalid_image")
        self.assertEqual([x["review_id"] for x in ledger.list_items()], ["svc-0002", "svc-0001"])
        self.assertEqual({x["track"] for x in ledger.list_items()}, {"corridor"})
        self.assertEqual(ledger.totals()["corridor_with_target"], 2)
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(out["annotated_zip_b64"]))) as az:
            self.assertEqual(sorted(az.namelist()), ["a_annotated.jpg", "b_annotated.jpg"])

        empty_svc = CorridorInspectionService(FakeCorridorPredictor(COR_DETS))
        filtered = empty_svc.inspect_batch_zip(data, corridor_polygon=POLYGON, conf=0.95)
        self.assertEqual(filtered["totals"]["processed"], 2)
        self.assertEqual(filtered["totals"]["with_target"], 0)
        self.assertEqual(filtered["totals"]["events"], 0)
        self.assertNotIn("annotated_zip_b64", filtered)

    def test_inspect_batch_zip_validation_errors(self):
        img = checkerboard_jpeg()
        good_zip = make_zip([("a.jpg", img)])
        svc = CorridorInspectionService(
            FakeCorridorPredictor([]), max_batch_upload_bytes=2048, max_batch_images=2,
        )
        cases = [
            (b"", POLYGON, {}, 400, "empty_zip"),
            (b"x" * 3000, POLYGON, {}, 413, "payload_too_large"),
            (b"not a zip", POLYGON, {}, 400, "invalid_zip"),
            (make_zip([("notes.txt", b"x")]), POLYGON, {}, 400, "empty_zip"),
            (good_zip, [[0.1, 0.1], [0.2, 0.2]], {}, 400, "invalid_corridor"),
            (good_zip, POLYGON, {"conf": 2}, 400, "invalid_conf"),
            (good_zip, POLYGON, {"gsd_cm_per_px": 0}, 400, "invalid_gsd"),
            (good_zip, POLYGON, {"buffer_m": 0}, 400, "invalid_buffer"),
        ]
        for data, poly, kwargs, status, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(ServiceError) as ctx:
                    svc.inspect_batch_zip(data, corridor_polygon=poly, **kwargs)
                self.assertEqual((ctx.exception.status, ctx.exception.code), (status, code))
        many = CorridorInspectionService(FakeCorridorPredictor([]), max_batch_images=2)
        with self.assertRaises(ServiceError) as ctx:
            many.inspect_batch_zip(
                make_zip([(f"{i}.jpg", img) for i in range(3)]), corridor_polygon=POLYGON,
            )
        self.assertEqual((ctx.exception.status, ctx.exception.code), (413, "too_many_images"))
        # 单张超过 max_upload_bytes：记为失败项，不中断整批
        tiny = CorridorInspectionService(FakeCorridorPredictor(COR_DETS), max_upload_bytes=128)
        out = tiny.inspect_batch_zip(
            make_zip([("a.jpg", img), ("b.jpg", img)]), corridor_polygon=POLYGON,
        )
        self.assertEqual((out["totals"]["processed"], out["totals"]["failed"]), (0, 2))
        self.assertEqual(out["items"][0]["error"], "payload_too_large")


class TestCorridorBatchManifest(unittest.TestCase):
    def test_manifest_defaults_and_per_image_overrides(self):
        img = checkerboard_jpeg()
        right_poly = [[0.9, 0.0], [0.98, 0.0], [0.98, 1.0], [0.9, 1.0]]
        manifest = {
            "defaults": {
                "corridor_polygon": POLYGON,
                "gsd_cm_per_px": 5.0,
                "buffer_m": 8.0,
                "conf": 0.25,
            },
            "images": {
                "frames/b.jpg": {
                    "corridor_polygon": right_poly,
                    "gsd_cm_per_px": 4.0,
                    "buffer_m": 6.0,
                    "conf": 0.30,
                },
                "ghost.jpg": {"conf": 0.2},
            },
        }
        data = make_zip([
            ("corridor_manifest.json", json.dumps(manifest).encode("utf-8")),
            ("frames/a.jpg", img),
            ("b.jpg", img),
        ])
        ledger = ReviewLedger()
        svc = CorridorInspectionService(
            FakeCorridorPredictor(COR_DETS), weights_name="fake_cor.pt", ledger=ledger,
        )
        # 不传查询参数，完全由 manifest 提供配置
        out = svc.inspect_batch_zip(data)
        self.assertEqual(out["corridor"]["mode"], "per_image_manifest")
        self.assertIsNone(out["corridor"]["polygon_norm"])
        self.assertEqual(out["manifest"], {
            "used": True, "file": "corridor_manifest.json", "entries": 2,
            "matched": 1, "unknown_images": ["ghost.jpg"],
        })
        by_name = {x["image"]: x for x in out["items"]}
        a, b = by_name["a.jpg"], by_name["b.jpg"]
        self.assertEqual(a["config_source"], "manifest_defaults")
        self.assertEqual(a["corridor"]["polygon_norm"], POLYGON)
        self.assertEqual(a["corridor"]["buffer_px"], 160.0)
        self.assertEqual(a["summary"]["total"], 2)
        self.assertEqual(b["config_source"], "manifest_image")
        self.assertEqual(b["corridor"]["polygon_norm"], right_poly)
        self.assertEqual(b["corridor"]["mode"], "metric_gsd")
        self.assertEqual(b["corridor"]["buffer_px"], 150.0)
        self.assertEqual(b["operating_point"]["conf"], 0.30)
        self.assertEqual(b["summary"]["total"], 0)
        self.assertEqual(out["totals"]["processed"], 2)
        self.assertEqual(out["totals"]["events"], 2)
        self.assertEqual(len(ledger.list_items()), 2)

    def test_manifest_missing_polygon_and_precedence(self):
        img = checkerboard_jpeg()
        manifest = {
            "images": {
                "a.jpg": {"conf": 0.2},
                "b.jpg": {"corridor_polygon": POLYGON},
            },
        }
        data = make_zip([
            ("corridor_manifest.json", json.dumps(manifest).encode("utf-8")),
            ("a.jpg", img),
            ("b.jpg", img),
        ])
        svc = CorridorInspectionService(FakeCorridorPredictor(COR_DETS))
        out = svc.inspect_batch_zip(data)
        self.assertEqual(out["totals"]["processed"], 1)
        self.assertEqual(out["totals"]["failed"], 1)
        by_name = {x["image"]: x for x in out["items"]}
        self.assertFalse(by_name["a.jpg"]["ok"])
        self.assertEqual(by_name["a.jpg"]["error"], "invalid_corridor")
        self.assertIn("manifest 配置无效", by_name["a.jpg"]["message"])
        self.assertTrue(by_name["b.jpg"]["ok"])
        self.assertEqual(by_name["b.jpg"]["config_source"], "manifest_image")
        # 查询参数是显式默认值：manifest 未覆盖的字段继承查询参数
        ledger = ReviewLedger()
        svc2 = CorridorInspectionService(FakeCorridorPredictor(COR_DETS), ledger=ledger)
        out2 = svc2.inspect_batch_zip(data, corridor_polygon=POLYGON, conf=0.4, gsd_cm_per_px=5.0)
        self.assertEqual(out2["totals"]["processed"], 2)
        by_name2 = {x["image"]: x for x in out2["items"]}
        self.assertEqual(by_name2["a.jpg"]["operating_point"]["conf"], 0.2)
        self.assertEqual(by_name2["a.jpg"]["corridor"]["mode"], "metric_gsd")
        self.assertEqual(by_name2["b.jpg"]["operating_point"]["conf"], 0.4)
        self.assertEqual(out2["manifest"]["matched"], 2)

    def test_manifest_offline_items_format(self):
        img = checkerboard_jpeg()
        right_poly = [[0.9, 0.0], [0.98, 0.0], [0.98, 1.0], [0.9, 1.0]]
        # 与 demo/batch_manifest.json / 离线 inspect_batch.py 相同结构：items + image + corridor
        manifest = {
            "name": "demo_offline_compatible",
            "note": "与离线 manifest 同格式",
            "items": [
                {
                    "id": "frame_00001", "image": "sample_road.jpg",
                    "line_id": "DEMO-LINE-01", "tower_span": "001-002",
                    "source": "VisDrone-demo", "gsd_cm_per_px": 5.0,
                    "buffer_m": 8.0, "conf": 0.25, "corridor": POLYGON,
                },
                {
                    "id": "frame_00002", "image": "sample_road_b.jpg",
                    "gsd_cm_per_px": 4.0, "buffer_m": 6.0,
                    "conf": 0.30, "corridor": right_poly,
                },
            ],
        }
        data = make_zip([
            ("corridor_manifest.json", json.dumps(manifest).encode("utf-8")),
            ("sample_road.jpg", img),
            ("sample_road_b.jpg", img),
            ("other.jpg", img),
        ])
        svc = CorridorInspectionService(FakeCorridorPredictor(COR_DETS))
        out = svc.inspect_batch_zip(data, corridor_polygon=POLYGON)
        self.assertEqual(out["manifest"]["name"], "demo_offline_compatible")
        self.assertEqual((out["manifest"]["entries"], out["manifest"]["matched"]), (2, 2))
        by_name = {x["image"]: x for x in out["items"]}
        self.assertEqual(by_name["sample_road.jpg"]["corridor"]["polygon_norm"], POLYGON)
        self.assertEqual(by_name["sample_road.jpg"]["config_source"], "manifest_image")
        self.assertEqual(by_name["sample_road_b.jpg"]["corridor"]["polygon_norm"], right_poly)
        self.assertEqual(by_name["sample_road_b.jpg"]["corridor"]["buffer_px"], 150.0)
        self.assertEqual(by_name["other.jpg"]["config_source"], "query")
        self.assertTrue(by_name["other.jpg"]["ok"])

    def test_manifest_invalid_and_too_large(self):
        img = checkerboard_jpeg()
        svc = CorridorInspectionService(FakeCorridorPredictor([]))
        bad_manifests = [
            (b"{not json", "invalid_manifest"),
            (json.dumps(["not", "object"]).encode(), "invalid_manifest"),
            (json.dumps({"images": []}).encode(), "invalid_manifest"),
            (json.dumps({"unknown": {}}).encode(), "invalid_manifest"),
            (json.dumps({"images": {"a.jpg": {"foo": 1}}}).encode(), "invalid_manifest"),
            (json.dumps({"images": {"a.jpg": {}, "./a.jpg": {}}}).encode(), "invalid_manifest"),
        ]
        for raw, code in bad_manifests:
            with self.subTest(code=code, raw=raw[:30]):
                zdata = make_zip([("corridor_manifest.json", raw), ("a.jpg", img)])
                with self.assertRaises(ServiceError) as ctx:
                    svc.inspect_batch_zip(zdata, corridor_polygon=POLYGON)
                self.assertEqual((ctx.exception.status, ctx.exception.code), (400, code))
        big = make_zip([
            ("corridor_manifest.json", b" " * (64 * 1024 + 1)),
            ("a.jpg", img),
        ])
        with self.assertRaises(ServiceError) as ctx:
            svc.inspect_batch_zip(big, corridor_polygon=POLYGON)
        self.assertEqual((ctx.exception.status, ctx.exception.code), (413, "manifest_too_large"))
        # 无 manifest 且无查询多边形：维持整批 400
        plain = make_zip([("a.jpg", img)])
        with self.assertRaises(ServiceError) as ctx:
            svc.inspect_batch_zip(plain)
        self.assertEqual((ctx.exception.status, ctx.exception.code), (400, "invalid_corridor"))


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

    def test_corridor_batch_http_and_export(self):
        port, _ = self.make_server(with_corridor=True)
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/health", timeout=5) as r:
            health = json.loads(r.read())
        self.assertEqual(health["endpoints"]["corridor_inspect_batch"], "POST /api/corridor/inspect_batch")
        with urllib.request.urlopen(base + "/corridor", timeout=5) as r:
            page = r.read().decode("utf-8")
        self.assertIn("/api/corridor/inspect_batch", page)
        self.assertIn('id="zipfile"', page)
        img = checkerboard_jpeg()
        zdata = make_zip([("a.jpg", img), ("b.jpg", img), ("bad.jpg", b"x"), ("note.txt", b"x")])
        qs = urllib.parse.urlencode({
            "corridor_polygon": json.dumps(POLYGON),
            "gsd_cm_per_px": "5.0", "buffer_m": "8.0", "conf": "0.25", "include_annotated": "1",
        })
        req = urllib.request.Request(
            base + "/api/corridor/inspect_batch?" + qs, data=zdata,
            method="POST", headers={"Content-Type": "application/zip"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.loads(r.read())
        self.assertEqual(r.status, 200)
        t = out["totals"]
        self.assertEqual((t["images"], t["processed"], t["failed"], t["events"], t["annotated_files"]), (3, 2, 1, 4, 2))
        self.assertEqual(out["corridor"]["mode"], "metric_gsd")
        self.assertEqual([x["review_id"] for x in out["items"] if x["ok"]], ["svc-0001", "svc-0002"])
        with urllib.request.urlopen(base + "/api/reviews", timeout=5) as r:
            reviews = json.loads(r.read())
        self.assertEqual(reviews["totals"]["items"], 2)
        self.assertEqual(reviews["totals"]["corridor_items"], 2)
        self.assertEqual(reviews["totals"]["corridor_with_target"], 2)

        err_cases = [
            ("/api/corridor/inspect_batch?conf=0.25", zdata, "application/zip", 400, "invalid_corridor"),
            ("/api/corridor/inspect_batch?corridor_polygon=notjson", zdata, "application/zip", 400, "invalid_corridor"),
            ("/api/corridor/inspect_batch?corridor_polygon=" + urllib.parse.quote(json.dumps(POLYGON)) + "&conf=abc",
             zdata, "application/zip", 400, "invalid_query"),
            ("/api/corridor/inspect_batch?corridor_polygon=" + urllib.parse.quote(json.dumps(POLYGON)),
             b"not a zip", "application/zip", 400, "invalid_zip"),
            ("/api/corridor/inspect_batch?corridor_polygon=" + urllib.parse.quote(json.dumps(POLYGON)),
             zdata, "text/plain", 415, "unsupported_media_type"),
        ]
        for path, data, ctype, status, code in err_cases:
            with self.subTest(code=code):
                req = urllib.request.Request(
                    base + path, data=data, method="POST", headers={"Content-Type": ctype},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=10)
                self.assertEqual(ctx.exception.code, status)
                self.assertEqual(json.loads(ctx.exception.read())["error"], code)

    def test_corridor_batch_manifest_http(self):
        port, _ = self.make_server(with_corridor=True)
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/corridor", timeout=5) as r:
            page = r.read().decode("utf-8")
        self.assertIn("corridor_manifest.json", page)
        img = checkerboard_jpeg()
        manifest = {
            "defaults": {"corridor_polygon": POLYGON, "gsd_cm_per_px": 5.0, "buffer_m": 8.0},
            "images": {"a.jpg": {"conf": 0.3}},
        }
        zdata = make_zip([
            ("corridor_manifest.json", json.dumps(manifest).encode("utf-8")),
            ("a.jpg", img),
            ("b.jpg", img),
        ])
        req = urllib.request.Request(
            base + "/api/corridor/inspect_batch", data=zdata,
            method="POST", headers={"Content-Type": "application/zip"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.loads(r.read())
        self.assertEqual(r.status, 200)
        self.assertTrue(out["manifest"]["used"])
        self.assertEqual(out["manifest"]["matched"], 1)
        by_name = {x["image"]: x for x in out["items"]}
        self.assertEqual(by_name["a.jpg"]["operating_point"]["conf"], 0.3)
        self.assertEqual(by_name["b.jpg"]["operating_point"]["conf"], 0.25)
        self.assertEqual(out["totals"]["processed"], 2)
        bad = make_zip([
            ("corridor_manifest.json", b"{bad json"),
            ("a.jpg", img),
        ])
        req = urllib.request.Request(
            base + "/api/corridor/inspect_batch", data=bad,
            method="POST", headers={"Content-Type": "application/zip"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 400)
        self.assertEqual(json.loads(ctx.exception.read())["error"], "invalid_manifest")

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
            ("POST", "/api/corridor/inspect_batch?corridor_polygon=" + urllib.parse.quote(json.dumps(POLYGON)),
             b"zip", "application/zip", 503, "track_disabled"),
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