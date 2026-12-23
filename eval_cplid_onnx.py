#!/usr/bin/env python3
"""Evaluate the exported CPLID ONNX model on the full 170-image validation split.

Uses Ultralytics validation (batch=1, imgsz=640, default val conf/iou) so
numbers are directly comparable to docs/cplid_metrics.json (PyTorch export).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="/home/user/Doubao/chats/38460609917498626/.cache/weights/cplid_y11n_640.onnx")
    ap.add_argument("--data", default="/home/user/Doubao/chats/38460609917498626/.cache/cplid_yolo/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="docs/cplid_onnx_val.json")
    args = ap.parse_args()

    import yaml
    from ultralytics import YOLO

    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    base = Path(cfg.get("path") or Path(args.data).parent)
    img_dir = base / str(cfg["val"])
    images = sum(1 for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    lbl_dir = Path(str(img_dir).replace("images", "labels"))
    instances = sum(sum(1 for line in p.read_text().splitlines() if line.strip())
                    for p in lbl_dir.glob("*.txt"))
    model = YOLO(args.onnx, task="detect")
    r = model.val(data=args.data, imgsz=args.imgsz, batch=1, workers=0, plots=False,
                  project="/tmp/cplid_onnx_val", name="val", exist_ok=True, verbose=False)
    b = r.box
    names = {int(k): str(v) for k, v in r.names.items()}
    per_class = {}
    for i, cls_idx in enumerate(b.ap_class_index):
        cname = names[int(cls_idx)]
        per_class[cname] = {
            "precision": round(float(b.p[i]), 4),
            "recall": round(float(b.r[i]), 4),
            "map50": round(float(b.ap50[i]), 4),
            "map50_95": round(float(b.maps[i]), 4),
        }
    report = {
        "weights": Path(args.onnx).name,
        "data": "data.yaml",
        "imgsz": args.imgsz,
        "eval_batch": 1,
        "images": images,
        "instances": instances,
        "overall": {
            "map50": round(float(b.map50), 4),
            "map50_95": round(float(b.map), 4),
            "precision": round(float(b.mp), 4),
            "recall": round(float(b.mr), 4),
        },
        "per_class": per_class,
        "compared_to_pytorch": "docs/cplid_metrics.json (mAP50 0.9610 / mAP50-95 0.7088)",
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
