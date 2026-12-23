#!/usr/bin/env python3
"""CPLID 缺陷运行点扫描：imgsz × conf 的召回/精确率/误报图统计。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

from eval_cplid import Image_size, iou_xyxy


def load_val(data_yaml: Path):
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    val_dir = root / cfg["val"]
    label_dir = root / "labels" / Path(cfg["val"]).name
    items = []
    for img_path in sorted(val_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        gt = []
        lp = label_dir / f"{img_path.stem}.txt"
        if lp.exists():
            for line in lp.read_text().splitlines():
                p = line.split()
                if len(p) == 5 and int(float(p[0])) == 1:
                    cx, cy, w, h = map(float, p[1:])
                    gt.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        items.append((img_path, gt))
    return items


def match_image(preds, gt_xyxy):
    """preds: [(conf, box_xyxy)] 已按 conf 降序；返回 TP 数。"""
    used = set()
    tp = 0
    for _, box in preds:
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gt_xyxy):
            if j in used:
                continue
            v = iou_xyxy(box, g)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= 0.5 and best_j >= 0:
            used.add(best_j)
            tp += 1
    return tp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz-list", default="640,960")
    ap.add_argument("--conf-list", default="0.10,0.15,0.25,0.35,0.50")
    ap.add_argument("--out", default="docs/cplid_sweep.json")
    args = ap.parse_args()

    imgszs = [int(x) for x in args.imgsz_list.split(",")]
    confs = [float(x) for x in args.conf_list.split(",")]
    items = load_val(Path(args.data))
    results = {"weights": Path(args.weights).name, "data": Path(args.data).name,
               "val_images": len(items), "val_defect_images": sum(1 for _, g in items if g),
               "val_defect_boxes": sum(len(g) for _, g in items),
               "runs": []}

    for imgsz in imgszs:
        model = YOLO(args.weights)
        per_image = []
        for img_path, gt in items:
            r = model.predict(source=str(img_path), imgsz=imgsz,
                              conf=min(confs), iou=0.7, device="cpu", verbose=False)[0]
            preds = []
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                cf = r.boxes.conf.cpu().numpy()
                for box, c, p in zip(xyxy, cls, cf):
                    if int(c) == 1:
                        preds.append((float(p), box))
            preds.sort(key=lambda x: -x[0])
            w, h = Image_size(img_path)
            gt_xyxy = [np.array([g[0] * w, g[1] * h, g[2] * w, g[3] * h]) for g in gt]
            per_image.append((gt_xyxy, preds))
        for conf in confs:
            tp = preds_n = gt_n = fp = detected = fp_images = 0
            for gt_xyxy, preds in per_image:
                filtered = [p for p in preds if p[0] >= conf]
                preds_n += len(filtered)
                gt_n += len(gt_xyxy)
                t = match_image(filtered, gt_xyxy)
                tp += t
                fp += len(filtered) - t
                if gt_xyxy and t > 0:
                    detected += 1
                if len(filtered) - t > 0:
                    fp_images += 1
            defect_images = results["val_defect_images"]
            rec = {"imgsz": imgsz, "conf": conf,
                   "defect_images_detected": detected,
                   "defect_image_recall": round(detected / defect_images, 4),
                   "defect_tp": tp, "defect_fp": fp, "defect_fn": gt_n - tp,
                   "defect_box_recall": round(tp / gt_n, 4),
                   "defect_box_precision": round(tp / preds_n, 4) if preds_n else 0.0,
                   "images_with_fp": fp_images}
            results["runs"].append(rec)
            print(f"imgsz={imgsz} conf={conf:.2f} img_recall={rec['defect_image_recall']:.3f} "
                  f"box_P={rec['defect_box_precision']:.3f} box_R={rec['defect_box_recall']:.3f} "
                  f"FP={fp} fp_imgs={fp_images}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())