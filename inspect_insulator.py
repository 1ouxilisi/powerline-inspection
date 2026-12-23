#!/usr/bin/env python3
"""绝缘子缺陷检测单图入口（CPLID 微调 YOLO11n）。"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

from powerline_inspect.inference import load_model, predict_with_model
from powerline_inspect.insulator import evaluate_defect_detections
from powerline_inspect.quality import assess_image_quality


def annotate_insulator(image_path: str, report: dict[str, Any]) -> Any:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    for kind, color, events in (
        ("insulator", (120, 220, 120), report["insulator_events"]),
        ("defect", (0, 0, 255), report["defect_events"]),
    ):
        for e in events:
            x1, y1, x2, y2 = [int(round(v)) for v in e["bbox_px"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{kind} {e['confidence']:.2f} {e['level']}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            y_text = max(14, y1 - 5)
            cv2.rectangle(img, (x1, y_text - th - 4), (x1 + tw + 6, y_text + 2), color, -1)
            cv2.putText(img, label, (x1 + 3, y_text - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description="绝缘子缺陷检测（CPLID 微调模型）")
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", default="demo/insulator")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35,
                    help="缺陷检测运行点（CPLID val 扫描推荐 0.35）")
    ap.add_argument("--critical-conf", type=float, default=0.50)
    ap.add_argument("--iou", type=float, default=0.7)
    args = ap.parse_args()

    model = load_model(args.weights)
    dets, meta = predict_with_model(
        model, args.image, weights_name=Path(args.weights).name,
        imgsz=args.imgsz, conf=args.conf, iou=args.iou,
    )
    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {args.image}")
    h, w = img.shape[:2]
    ev = evaluate_defect_detections(
        dets, w, h, min_conf=args.conf, critical_conf=args.critical_conf,
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    annotated_path = out / f"{stem}_annotated.jpg"
    cv2.imwrite(str(annotated_path), annotate_insulator(args.image, ev),
                [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    report = {
        "project": "powerline-uav-inspection",
        "task": "绝缘子缺陷检测（CPLID 公开数据集微调 YOLO11n）",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "image": str(args.image),
        "image_size": [w, h],
        "model": meta,
        "image_quality": assess_image_quality(img),
        "summary": ev["summary"],
        "defect_events": ev["defect_events"],
        "insulator_events": ev["insulator_events"],
        "human_review_required": True,
        "scope_note": (
            "模型在 CPLID 公开数据集（600 正常 + 248 含合成/真实缺陷图像）上微调，"
            "仅用于绝缘子串与缺陷候选检测演示；CPLID 缺陷部分包含合成图像，"
            "不能代表现场泛化精度，必须人工复核。"
        ),
    }
    report_path = out / f"{stem}_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps({
        "summary": ev["summary"],
        "artifacts": {
            "annotated_image": str(annotated_path),
            "report_json": str(report_path),
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())