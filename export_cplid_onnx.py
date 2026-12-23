#!/usr/bin/env python3
"""Export the CPLID insulator/defect YOLO11n checkpoint to ONNX (CPU-focused deployment)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/user/Doubao/chats/38460609917498626/.cache/weights/cplid_y11n_640_best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--out", default="/home/user/Doubao/chats/38460609917498626/.cache/weights/cplid_y11n_640.onnx")
    ap.add_argument("--report", default="docs/cplid_onnx_export.json")
    args = ap.parse_args()

    weights = Path(args.weights).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, opset=args.opset,
                                 simplify=False, dynamic=False, half=False, batch=1))
    if exported.resolve() != out_path:
        out_path.write_bytes(exported.read_bytes())
    size_mb = round(out_path.stat().st_size / 1024 / 1024, 2)
    report = {
        "project": "powerline-uav-inspection",
        "track": "B_insulator",
        "weights": weights.name,
        "onnx": out_path.name,
        "input": f"1x3x{args.imgsz}x{args.imgsz}",
        "opset": args.opset,
        "size_mb": size_mb,
        "sha256": __import__("hashlib").sha256(out_path.read_bytes()).hexdigest(),
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
