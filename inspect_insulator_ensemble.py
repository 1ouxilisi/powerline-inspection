#!/usr/bin/env python3
"""绝缘子缺陷集成巡检：全图 + 2×2 重叠切片，融合后输出逐图标注/JSON + CSV + 看板。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

from inspect_insulator import annotate_insulator
from powerline_inspect.ensemble import (
    DEFAULT_FINAL_CONF,
    DEFAULT_MEAN_SUPPORT,
    DEFAULT_MIN_SUPPORT,
    DEFAULT_NMS_IOU,
    DEFAULT_SUPPORT_FLOOR,
    fuse_insulator_detections,
    tile_windows,
)
from powerline_inspect.inference import load_model, predict_boxes_with_model
from powerline_inspect.insulator import evaluate_defect_detections
from powerline_inspect.insulator_batch import (
    build_insulator_batch_report,
    write_insulator_batch_outputs,
)
from powerline_inspect.quality import assess_image_quality

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _safe_stem(text: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._") or "item"
    return stem[:80]


def _parse_tiles(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)x(\d+)", text.strip().lower())
    if not m:
        raise ValueError(f"--tiles 需要类似 2x2，收到: {text}")
    rows, cols = int(m.group(1)), int(m.group(2))
    if rows <= 0 or cols <= 0:
        raise ValueError("--tiles 行列必须为正数")
    return rows, cols


def main() -> int:
    ap = argparse.ArgumentParser(description="绝缘子缺陷集成巡检（全图 + 重叠切片融合）")
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", default="demo/insulator_ensemble")
    ap.add_argument("--name", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=DEFAULT_FINAL_CONF,
                    help="最终缺陷运行点")
    ap.add_argument("--critical-conf", type=float, default=0.50)
    ap.add_argument("--tiles", default="2x2", help="切片网格，例如 2x2")
    ap.add_argument("--overlap", type=float, default=0.3)
    ap.add_argument("--candidate-conf", type=float, default=0.05,
                    help="全图/切片候选下限，融合后仍按 --conf 过滤")
    ap.add_argument("--iou", type=float, default=0.7, help="单次推理 NMS IoU")
    ap.add_argument("--support-floor", type=float, default=DEFAULT_SUPPORT_FLOOR)
    ap.add_argument("--min-support", type=int, default=DEFAULT_MIN_SUPPORT)
    ap.add_argument("--mean-support", type=float, default=DEFAULT_MEAN_SUPPORT)
    ap.add_argument("--nms-iou", type=float, default=DEFAULT_NMS_IOU)
    args = ap.parse_args()

    rows, cols = _parse_tiles(args.tiles)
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
    config = {
        "weights": weights_name,
        "tiles": f"{rows}x{cols}",
        "rows": rows,
        "cols": cols,
        "overlap": args.overlap,
        "imgsz": args.imgsz,
        "candidate_conf": args.candidate_conf,
        "final_conf": args.conf,
        "critical_conf": args.critical_conf,
        "inference_iou": args.iou,
        "support_floor": args.support_floor,
        "min_support": args.min_support,
        "mean_support_target": args.mean_support,
        "nms_iou": args.nms_iou,
        "scope_note": (
            "融合阈值在同一 170 张 CPLID 验证集上选择，未设独立测试集；"
            "不能代表现场泛化精度，所有结果均需人工复核。"
        ),
    }
    scope_note = (
        "本批处理为全图 + 2×2 重叠切片融合：全图保留常规候选，切片仅在"
        "多切片高置信共识或全图同位置支持时补充 defect；每张图共 1 次全图 + "
        "4 次切片 ONNX 推理，主机 CPU 实测，不是边缘设备。CPLID 缺陷部分含"
        "合成图像，融合阈值在同一验证集上选择，仍需人工复核。"
    )

    items: list[dict[str, Any]] = []
    used_stems: set[str] = set()
    for idx, image_path in enumerate(files, start=1):
        stem = _safe_stem(image_path.stem)
        if stem in used_stems:
            stem = f"{stem}_{idx:02d}"
        used_stems.add(stem)
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")
        h, w = img.shape[:2]

        full_dets, meta = predict_boxes_with_model(
            model, img, weights_name=weights_name,
            imgsz=args.imgsz, conf=args.candidate_conf, iou=args.iou,
        )
        tile_dets: list[dict[str, Any]] = []
        windows = tile_windows(w, h, rows=rows, cols=cols, overlap=args.overlap)
        for win in windows:
            tile = img[win["y0"]:win["y1"], win["x0"]:win["x1"]]
            dets, _ = predict_boxes_with_model(
                model, tile, weights_name=weights_name,
                imgsz=args.imgsz, conf=args.candidate_conf, iou=args.iou,
            )
            for det in dets:
                b = det["bbox"]
                tile_dets.append({
                    "class_name": det["class_name"],
                    "confidence": det["confidence"],
                    "bbox": [
                        b[0] + win["x0"], b[1] + win["y0"],
                        b[2] + win["x0"], b[3] + win["y0"],
                    ],
                    "tile": win["id"],
                })

        fused_defects, fused_insulators, stats = fuse_insulator_detections(
            full_dets, tile_dets,
            final_conf=args.conf, support_floor=args.support_floor,
            min_support=args.min_support, mean_support_target=args.mean_support,
            nms_iou=args.nms_iou,
        )
        fused = fused_defects + fused_insulators
        ev = evaluate_defect_detections(
            fused, w, h, min_conf=args.conf, critical_conf=args.critical_conf,
        )
        annotated_path = items_dir / f"{stem}_annotated.jpg"
        cv2.imwrite(
            str(annotated_path), annotate_insulator(str(image_path), ev),
            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
        )
        quality = assess_image_quality(img)
        report = {
            "project": "powerline-uav-inspection",
            "task": "绝缘子缺陷集成巡检（全图 + 重叠切片融合）",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "image": image_path.name,
            "image_size": [w, h],
            "model": {**meta, "weights": weights_name},
            "ensemble": config,
            "fusion_stats": stats,
            "image_quality": quality,
            "summary": ev["summary"],
            "defect_events": ev["defect_events"],
            "insulator_events": ev["insulator_events"],
            "human_review_required": True,
            "scope_note": scope_note,
        }
        report_path = items_dir / f"{stem}_report.json"
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        items.append({
            "id": image_path.stem,
            "image": image_path.name,
            "image_size": [w, h],
            "summary": ev["summary"],
            "fusion_stats": stats,
            "quality": quality,
            "annotated_rel": annotated_path.relative_to(out_dir).as_posix(),
            "report_rel": report_path.relative_to(out_dir).as_posix(),
        })
        s = ev["summary"]
        print(
            f"[{idx}/{len(files)}] {image_path.stem}: defects={s['defect_count']} "
            f"max={s['max_level']} insulators={s['insulator_count']} "
            f"tile_added={stats['accepted_tile_defects']}",
            flush=True,
        )

    batch = build_insulator_batch_report(
        args.name or images_dir.name, items,
        datetime.now().isoformat(timespec="seconds"),
    )
    batch["ensemble"] = config
    batch["scope_note"] = scope_note
    artifacts = write_insulator_batch_outputs(out_dir, batch)
    print(json.dumps(
        {"totals": batch["totals"], "artifacts": artifacts},
        ensure_ascii=False, indent=2,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())