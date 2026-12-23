"""本地服务基准辅助函数单测（不加载权重）。"""
import base64
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from powerline_inspect.service_bench import (
    build_corridor_payload,
    nearest_rank_ms,
    run_endpoint_level,
    summarize_latencies,
)


class _BenchHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if self.path.startswith("/bad"):
            body = b'{"error":"bad"}'
            self.send_response(500)
        else:
            body = b'{"ok":true}'
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestServiceBench(unittest.TestCase):
    def test_nearest_rank_and_summary(self):
        xs = [10, 20, 30, 40, 50]
        self.assertEqual(nearest_rank_ms(xs, 0.50), 30)
        self.assertEqual(nearest_rank_ms(xs, 0.95), 50)
        self.assertEqual(nearest_rank_ms([42.34], 0.50), 42.3)
        self.assertIsNone(nearest_rank_ms([], 0.5))
        with self.assertRaises(ValueError):
            nearest_rank_ms(xs, 0)
        self.assertEqual(
            summarize_latencies(xs),
            {"count": 5, "p50_ms": 30.0, "p95_ms": 50.0, "mean_ms": 30.0, "max_ms": 50.0},
        )
        self.assertEqual(
            summarize_latencies([]),
            {"count": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None, "max_ms": None},
        )

    def test_build_corridor_payload(self):
        raw = b"fake-jpeg-bytes"
        body = build_corridor_payload(
            raw, polygon=[[0, 0], [1, 0], [1, 1]],
            gsd_cm_per_px=5.0, buffer_m=8.0, conf=0.25, name="road.jpg",
        )
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(base64.b64decode(payload["image_b64"]), raw)
        self.assertEqual(payload["corridor_polygon"], [[0, 0], [1, 0], [1, 1]])
        self.assertEqual(payload["gsd_cm_per_px"], 5.0)
        self.assertEqual(payload["buffer_m"], 8.0)
        self.assertEqual(payload["conf"], 0.25)
        self.assertEqual(payload["name"], "road.jpg")
        minimal = json.loads(build_corridor_payload(raw, polygon=[[0, 0], [1, 0], [1, 1]]))
        self.assertEqual(set(minimal), {"image_b64", "corridor_polygon"})

    def test_run_endpoint_level_counts_success_and_errors(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _BenchHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(timeout=2)))
        ok = run_endpoint_level(
            f"http://127.0.0.1:{port}/ok", b"{}", "application/json",
            requests=6, concurrency=3, timeout=5,
        )
        self.assertEqual((ok["requests"], ok["concurrency"], ok["ok"], ok["errors"]), (6, 3, 6, 0))
        self.assertEqual(ok["count"], 6)
        self.assertGreater(ok["rps"], 0)
        self.assertEqual(ok["response_bytes_max"], len(b'{"ok":true}'))
        self.assertIsNotNone(ok["p50_ms"])
        bad = run_endpoint_level(
            f"http://127.0.0.1:{port}/bad", b"{}", "application/json",
            requests=3, concurrency=2, timeout=5,
        )
        self.assertEqual((bad["ok"], bad["errors"]), (0, 3))
        self.assertEqual(bad["error_samples"], ["HTTP 500"] * 3)
        with self.assertRaises(ValueError):
            run_endpoint_level(f"http://127.0.0.1:{port}/ok", b"{}", "application/json", requests=0)


if __name__ == "__main__":
    unittest.main()