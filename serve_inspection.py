#!/usr/bin/env python3
"""双轨本地 HTTP 服务入口：轨道 A 走廊隐患 + 轨道 B 绝缘子缺陷 + 共享复核台账。

- 单图 / ZIP 批量（绝缘子）：POST /api/inspect、POST /api/inspect_batch，上传页 GET /
- 单图（走廊）：POST /api/corridor/inspect，上传页 GET /corridor
- 共享台账：GET /api/reviews、POST /api/reviews/{id}/status、GET /api/reviews/export
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from powerline_inspect.corridor_service import CorridorInspectionService
from powerline_inspect.inference import load_model, predict_boxes_with_model
from powerline_inspect.review_ledger import ReviewLedger
from powerline_inspect.service import InspectionService, create_server


def main() -> int:
    ap = argparse.ArgumentParser(description="双轨本地 HTTP 巡检服务（走廊隐患 + 绝缘子缺陷）")
    ap.add_argument("--insulator-weights", required=True, help="轨道 B 权重（.onnx 或 .pt）")
    ap.add_argument("--corridor-weights", required=True, help="轨道 A 权重（.pt 或静态 .onnx；ONNX 输入尺寸需与 --corridor-imgsz 一致）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ins-imgsz", type=int, default=640)
    ap.add_argument("--ins-conf", type=float, default=0.35)
    ap.add_argument("--ins-critical-conf", type=float, default=0.50)
    ap.add_argument("--ins-iou", type=float, default=0.7)
    ap.add_argument("--corridor-imgsz", type=int, default=960)
    ap.add_argument("--corridor-conf", type=float, default=0.25)
    ap.add_argument("--corridor-iou", type=float, default=0.7)
    ap.add_argument("--buffer-ratio", type=float, default=0.12)
    ap.add_argument("--buffer-m", type=float, default=10.0)
    ap.add_argument("--max-upload-mb", type=int, default=8)
    ap.add_argument("--max-batch-upload-mb", type=int, default=32)
    ap.add_argument("--max-batch-images", type=int, default=50)
    ap.add_argument("--review-log", default="", help="可选：共享复核台账 JSON 文件路径")
    ap.add_argument("--max-review-items", type=int, default=100)
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    if args.max_upload_mb <= 0 or args.max_batch_upload_mb <= 0:
        raise SystemExit("--max-upload-mb / --max-batch-upload-mb 必须为正数")
    if args.max_batch_images <= 0:
        raise SystemExit("--max-batch-images 必须为正数")
    ins_weights = Path(args.insulator_weights)
    cor_weights = Path(args.corridor_weights)
    if not ins_weights.is_file():
        raise SystemExit(f"轨道 B 权重不存在: {ins_weights}")
    if not cor_weights.is_file():
        raise SystemExit(f"轨道 A 权重不存在: {cor_weights}")
    try:
        ledger = ReviewLedger(
            max_items=args.max_review_items,
            store_path=args.review_log or None,
        )
    except (ValueError, OSError) as err:
        raise SystemExit(f"复核台账初始化失败: {err}")

    ins_model = load_model(str(ins_weights))
    cor_model = load_model(str(cor_weights))

    def ins_predict(image, conf: float, iou: float):
        return predict_boxes_with_model(
            ins_model, image, weights_name=ins_weights.name,
            imgsz=args.ins_imgsz, conf=conf, iou=iou,
        )

    def cor_predict(image, conf: float, iou: float):
        return predict_boxes_with_model(
            cor_model, image, weights_name=cor_weights.name,
            imgsz=args.corridor_imgsz, conf=conf, iou=iou,
        )

    service = InspectionService(
        ins_predict, weights_name=ins_weights.name,
        default_conf=args.ins_conf, critical_conf=args.ins_critical_conf,
        iou=args.ins_iou, max_upload_bytes=args.max_upload_mb * 1024 * 1024,
        max_batch_upload_bytes=args.max_batch_upload_mb * 1024 * 1024,
        max_batch_images=args.max_batch_images,
        ledger=ledger,
    )
    corridor_service = CorridorInspectionService(
        cor_predict, weights_name=cor_weights.name,
        default_conf=args.corridor_conf, iou=args.corridor_iou,
        imgsz=args.corridor_imgsz, default_buffer_ratio=args.buffer_ratio,
        default_buffer_m=args.buffer_m,
        max_upload_bytes=args.max_upload_mb * 1024 * 1024,
        ledger=ledger,
    )

    ins_warmup_ms = None
    cor_warmup_ms = None
    if not args.no_warmup:
        t0 = time.perf_counter()
        ins_predict(np.zeros((args.ins_imgsz, args.ins_imgsz, 3), dtype=np.uint8), args.ins_conf, args.ins_iou)
        ins_warmup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        t0 = time.perf_counter()
        cor_predict(np.zeros((args.corridor_imgsz, args.corridor_imgsz, 3), dtype=np.uint8), args.corridor_conf, args.corridor_iou)
        cor_warmup_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    server = create_server(args.host, args.port, service, corridor_service=corridor_service)
    print(
        f"serving on http://{args.host}:{args.port}  "
        f"insulator={ins_weights.name} (warmup_ms={ins_warmup_ms})  "
        f"corridor={cor_weights.name} (warmup_ms={cor_warmup_ms})  "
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