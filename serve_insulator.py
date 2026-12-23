#!/usr/bin/env python3
"""本地 HTTP 推理服务入口：GET / 上传页，POST /api/inspect，GET /health。"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from powerline_inspect.inference import load_model, predict_boxes_with_model
from powerline_inspect.review_ledger import ReviewLedger
from powerline_inspect.service import (
    MAX_UPLOAD_BYTES,
    InspectionService,
    create_server,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="绝缘子缺陷检测本地 HTTP 服务")
    ap.add_argument("--weights", required=True, help="CPLID YOLO11n 权重（.onnx 或 .pt）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--critical-conf", type=float, default=0.50)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-upload-mb", type=int, default=MAX_UPLOAD_BYTES // (1024 * 1024))
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--review-log", default="", help="可选：复核台账 JSON 文件路径（默认仅内存保存）")
    ap.add_argument("--max-review-items", type=int, default=100)
    args = ap.parse_args()
    if args.max_upload_mb <= 0:
        raise SystemExit("--max-upload-mb 必须为正数")
    weights = Path(args.weights)
    if not weights.is_file():
        raise SystemExit(f"权重不存在: {weights}")

    try:
        ledger = ReviewLedger(
            max_items=args.max_review_items,
            store_path=args.review_log or None,
        )
    except (ValueError, OSError) as err:
        raise SystemExit(f"复核台账初始化失败: {err}")

    model = load_model(str(weights))
    weights_name = weights.name

    def predict(image, conf: float, iou: float):
        return predict_boxes_with_model(
            model, image, weights_name=weights_name,
            imgsz=args.imgsz, conf=conf, iou=iou,
        )

    service = InspectionService(
        predict, weights_name=weights_name,
        default_conf=args.conf, critical_conf=args.critical_conf,
        iou=args.iou, max_upload_bytes=args.max_upload_mb * 1024 * 1024,
        ledger=ledger,
    )
    warmup_ms = None
    if not args.no_warmup:
        t0 = time.perf_counter()
        predict(np.zeros((640, 640, 3), dtype=np.uint8), args.conf, args.iou)
        warmup_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    server = create_server(args.host, args.port, service)
    print(
        f"serving on http://{args.host}:{args.port}  weights={weights_name}  "
        f"warmup_ms={warmup_ms}  max_upload={args.max_upload_mb}MB  "
        f"review_log={args.review_log or 'memory'}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("shutting down", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())