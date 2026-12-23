#!/usr/bin/env python3
"""评测 CPLID 微调模型：Ultralytics 总体指标 + 缺陷类运行点（conf=0.25）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser(description="CPLID 模型评测")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="缺陷运行点置信度")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = YOLO(args.weights)
    m = model.val(data=args.data, imgsz=args.imgsz, batch=8, device="cpu",
                  conf=0.001, iou=0.7, verbose=False, plots=False)
    names = {int(k): str(v) for k, v in m.names.items()}
    maps = [float(v) for v in m.box.maps]
    metrics = {
        "weights": Path(args.weights).name,
        "data": Path(args.data).name,
        "imgsz": args.imgsz,
        "overall": {
            "map50": round(float(m.box.map50), 4),
            "map50_95": round(float(m.box.map), 4),
            "precision": round(float(m.box.mp), 4),
            "recall": round(float(m.box.mr), 4),
        },
        "per_class_map50_95": {names.get(i, str(i)): round(v, 4)
                               for i, v in enumerate(maps)},
        "runtime_eval": {"conf": args.conf, "iou_threshold": 0.5},
    }

    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    val_dir = root / cfg["val"]
    label_dir = root / "labels" / Path(cfg["val"]).name
    gt_boxes_total = 0
    pred_boxes_total = 0
    tp_total = 0
    defect_images = 0
    detected_images = 0
    for img_path in sorted(val_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        label_path = label_dir / f"{img_path.stem}.txt"
        gt = []
        if label_path.exists():
            for line in label_path.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5 and int(float(parts[0])) == 1:
                    cx, cy, w, h = map(float, parts[1:])
                    gt.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        if not gt:
            continue
        defect_images += 1
        gw, gh = Image_size(img_path)
        gt_xyxy = [np.array([g[0] * gw, g[1] * gh, g[2] * gw, g[3] * gh]) for g in gt]
        r = model.predict(source=str(img_path), imgsz=args.imgsz, conf=args.conf,
                          iou=0.7, device="cpu", verbose=False)[0]
        preds = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            for box, c, p in zip(xyxy, cls, confs):
                if int(c) == 1:
                    preds.append((float(p), box))
        preds.sort(key=lambda x: -x[0])
        gt_boxes_total += len(gt_xyxy)
        pred_boxes_total += len(preds)
        used = set()
        matched_this_image = 0
        for _, box in preds:
            best_iou, best_j = 0.0, -1
            for j, gbox in enumerate(gt_xyxy):
                if j in used:
                    continue
                v = iou_xyxy(box, gbox)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= 0.5 and best_j >= 0:
                used.add(best_j)
                tp_total += 1
                matched_this_image += 1
        if matched_this_image > 0:
            detected_images += 1

    metrics["runtime_eval"].update({
        "val_defect_images": defect_images,
        "detected_defect_images": detected_images,
        "defect_image_recall": round(detected_images / defect_images, 4) if defect_images else None,
        "defect_gt_boxes": gt_boxes_total,
        "defect_pred_boxes": pred_boxes_total,
        "defect_true_positives": tp_total,
        "defect_box_recall": round(tp_total / gt_boxes_total, 4) if gt_boxes_total else None,
        "defect_box_precision": round(tp_total / pred_boxes_total, 4) if pred_boxes_total else None,
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


def Image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


if __name__ == "__main__":
    raise SystemExit(main())