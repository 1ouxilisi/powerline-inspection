#!/usr/bin/env python3
"""绝缘子缺陷批量巡检入口：一次加载权重，输出逐图标注/JSON + CSV + 看板。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import cv2

from inspect_insulator import annotate_insulator
from powerline_inspect.inference import load_model, predict_with_model
from powerline_inspect.insulator import evaluate_defect_detections
from powerline_inspect.quality import assess_image_quality
from powerline_inspect.insulator_batch import (
    build_insulator_batch_report,
    write_insulator_batch_outputs,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _safe_stem(text: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._") or "item"
    return stem[:80]


def main() -> int:
    ap = argparse.ArgumentParser(description="绝缘子缺陷批量巡检（CPLID 微调 YOLO11n）")
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", default="demo/insulator_batch")
    ap.add_argument("--name", default=None, help="批次名称，默认取目录名")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35,
                    help="缺陷检测运行点（CPLID val 扫描推荐 0.35）")
    ap.add_argument("--critical-conf", type=float, default=0.50)
    ap.add_argument("--iou", type=float, default=0.7)
    args = ap.parse_args()

    images_dir = Path(args.images_dir)
    files = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise ValueError(f"目录中没有图像: {images_dir}")
    if args.limit:
        files = files[:args.limit]

    out_dir = Path(args.out_dir)
    items_dir = out_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.weights)
    weights_name = Path(args.weights).name
    items = []
    used_stems: set[str] = set()
    scope_note = (
        "模型在 CPLID 公开数据集（600 正常 + 248 含合成/真实缺陷图像）上微调，"
        "仅用于绝缘子串与缺陷候选检测演示；CPLID 缺陷部分包含合成图像，"
        "不能代表现场泛化精度，必须人工复核。"
    )

    for idx, image_path in enumerate(files, start=1):
        stem = _safe_stem(image_path.stem)
        if stem in used_stems:
            stem = f"{stem}_{idx:02d}"
        used_stems.add(stem)
        dets, meta = predict_with_model(
            model, str(image_path), weights_name=weights_name,
            imgsz=args.imgsz, conf=args.conf, iou=args.iou,
        )
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")
        h, w = img.shape[:2]
        ev = evaluate_defect_detections(
            dets, w, h, min_conf=args.conf, critical_conf=args.critical_conf,
        )
        annotated_path = items_dir / f"{stem}_annotated.jpg"
        cv2.imwrite(str(annotated_path), annotate_insulator(str(image_path), ev),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        report = {
            "project": "powerline-uav-inspection",
            "task": "绝缘子缺陷检测（CPLID 公开数据集微调 YOLO11n）",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "image": image_path.name,
            "image_size": [w, h],
            "model": meta,
            "image_quality": assess_image_quality(img),
            "summary": ev["summary"],
            "defect_events": ev["defect_events"],
            "insulator_events": ev["insulator_events"],
            "human_review_required": True,
            "scope_note": scope_note,
        }
        report_path = items_dir / f"{stem}_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        items.append({
            "id": image_path.stem,
            "image": image_path.name,
            "image_size": [w, h],
            "summary": ev["summary"],
            "quality": report["image_quality"],
            "annotated_rel": annotated_path.relative_to(out_dir).as_posix(),
            "report_rel": report_path.relative_to(out_dir).as_posix(),
        })
        s = ev["summary"]
        print(f"[{idx}/{len(files)}] {image_path.stem}: defects={s['defect_count']} "
              f"max={s['max_level']} insulators={s['insulator_count']}")

    batch = build_insulator_batch_report(
        args.name or images_dir.name, items,
        datetime.now().isoformat(timespec="seconds"),
    )
    artifacts = write_insulator_batch_outputs(out_dir, batch)
    print(json.dumps({"totals": batch["totals"], "artifacts": artifacts},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
