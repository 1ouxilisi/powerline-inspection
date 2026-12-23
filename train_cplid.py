#!/usr/bin/env python3
"""在 CPLID YOLO 数据集上微调 YOLO11n（CPU 可复现配置）。"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> int:
    ap = argparse.ArgumentParser(description="CPLID 绝缘子/缺陷 YOLO11n 微调")
    ap.add_argument("--data", required=True, help="data.yaml 路径")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--project", default="cplid_runs")
    ap.add_argument("--name", default="cplid_y11n_640")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache", default="ram")
    args = ap.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        close_mosaic=1,
        cache=args.cache,
        plots=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())