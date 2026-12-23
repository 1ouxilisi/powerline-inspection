#!/usr/bin/env python3
"""命令行入口：对单张航拍图执行电力走廊外部隐患巡检。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from powerline_inspect.inference import run_inspection
from powerline_inspect.rules import load_corridor


def main() -> int:
    parser = argparse.ArgumentParser(description="电力线路走廊外部隐患巡检 MVP")
    parser.add_argument("--image", required=True, help="输入航拍图路径")
    parser.add_argument("--weights", required=True, help="YOLO11 权重路径")
    parser.add_argument("--corridor", default="corridor.example.json",
                        help="走廊多边形配置 JSON")
    parser.add_argument("--out-dir", default="demo", help="输出目录")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--buffer-ratio", type=float, default=0.12)
    parser.add_argument("--gsd-cm-per-px", type=float, default=None,
                        help="可选：地面采样距离 cm/px；提供后按米制缓冲区计算")
    parser.add_argument("--buffer-m", type=float, default=None,
                        help="GSD 模式下的缓冲区宽度（米），默认 10 或配置文件值")
    args = parser.parse_args()

    corridor = load_corridor(args.corridor)
    gsd = args.gsd_cm_per_px
    if gsd is None:
        gsd = corridor.get("gsd_cm_per_px")
    buffer_m = args.buffer_m
    if buffer_m is None:
        buffer_m = corridor.get("buffer_m", 10.0)
    report = run_inspection(
        args.image, args.weights, corridor["polygon"], args.out_dir,
        imgsz=args.imgsz, buffer_ratio=args.buffer_ratio,
        buffer_m=float(buffer_m), gsd_cm_per_px=gsd,
    )
    summary = report["summary"]
    print(json.dumps({
        "summary": summary,
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())