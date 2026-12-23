#!/usr/bin/env python3
"""轨道 B 绝缘子 ONNX 模型的合成扰动鲁棒性评估。

在同一批 CPLID val 图像（50 张缺陷图 + 120 张正常图）上，固定运行点
imgsz=640 / conf=0.35 / critical_conf=0.50，对图像施加确定性合成扰动后逐张推理，
统计图像级缺陷图检出 / 正常图误报，以及缺陷框级 TP/FP/FN（IoU 0.5 贪心匹配）。

边界：同一批 CPLID 验证图上的合成图像退化，不是现场跨相机/天气泛化测试，
也不是鲁棒性训练；结果只能说明该运行点对扰动敏感度，不能当作生产验收。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

from powerline_inspect.corridor_eval import load_yolo_labels
from powerline_inspect.inference import load_model, predict_boxes_with_model
from powerline_inspect.insulator import evaluate_defect_detections
from powerline_inspect.robustness import (
    CONDITIONS,
    apply_condition,
    evaluate_condition_records,
    summarize_conditions,
)

ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CPLID_CLASSES = ["insulator", "defect"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="绝缘子 ONNX 合成扰动鲁棒性评估（CPLID val）")
    ap.add_argument("--onnx", default="/home/user/Doubao/chats/38460609917498626/.cache/weights/cplid_y11n_640.onnx")
    ap.add_argument("--images-dir", default="/home/user/Doubao/chats/38460609917498626/.cache/cplid_yolo/images/val")
    ap.add_argument("--labels-dir", default="/home/user/Doubao/chats/38460609917498626/.cache/cplid_yolo/labels/val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--critical-conf", type=float, default=0.50)
    ap.add_argument("--iou", type=float, default=0.7, help="模型 NMS IoU")
    ap.add_argument("--box-match-iou", type=float, default=0.5, help="缺陷框真值匹配 IoU")
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--conditions", default=",".join(c[0] for c in CONDITIONS),
                    help="逗号分隔的扰动条件 id，默认全部")
    ap.add_argument("--out", default="docs/cplid_robustness.json")
    args = ap.parse_args()

    conditions_meta = {c[0]: {"label": c[1], "description": c[2]} for c in CONDITIONS}
    selected = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = [c for c in selected if c not in conditions_meta]
    if unknown:
        raise SystemExit(f"未知扰动条件: {unknown}; 可选: {list(conditions_meta)}")
    if "clean" not in selected:
        selected = ["clean"] + selected
    # 保持 CONDITIONS 中的展示顺序
    selected = [cid for cid, _, _ in CONDITIONS if cid in selected]

    images_dir, labels_dir = Path(args.images_dir), Path(args.labels_dir)
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise SystemExit(f"目录中没有图像: {images_dir}")
    if args.limit:
        files = files[: args.limit]

    records_by_cond: dict[str, list[dict[str, Any]]] = {cid: [] for cid in selected}
    t0 = time.perf_counter()
    model = load_model(args.onnx)
    load_seconds = time.perf_counter() - t0
    weights_name = Path(args.onnx).name
    gt_insulator_boxes = 0
    gt_defect_boxes = 0
    cond_seconds: dict[str, float] = {}

    # 逐图读取一次；对每个扰动条件分别推理（不缓存中间预测，避免伪造计时）
    for cid in selected:
        c0 = time.perf_counter()
        n = len(files)
        for idx, image_path in enumerate(files):
            img = cv2.imread(str(image_path))
            if img is None:
                raise FileNotFoundError(f"无法读取图像: {image_path}")
            h, w = img.shape[:2]
            label_path = labels_dir / f"{image_path.stem}.txt"
            gts = load_yolo_labels(label_path, w, h, class_names=CPLID_CLASSES)
            if cid == selected[0]:
                gt_defect_boxes += sum(1 for g in gts if g["class_name"] == "defect")
                gt_insulator_boxes += sum(1 for g in gts if g["class_name"] == "insulator")
            perturbed = apply_condition(img, cid, seed=args.seed + idx)
            dets, _meta = predict_boxes_with_model(
                model, perturbed, weights_name=weights_name,
                imgsz=args.imgsz, conf=args.conf, iou=args.iou,
            )
            ev = evaluate_defect_detections(
                dets, w, h, min_conf=args.conf, critical_conf=args.critical_conf,
            )
            records_by_cond[cid].append({
                "id": image_path.stem,
                "gts": gts,
                "defect_events": ev["defect_events"],
                "insulator_count": ev["summary"]["insulator_count"],
            })
            if (idx + 1) % 50 == 0 or idx + 1 == n:
                print(f"[{cid}] {idx + 1}/{n} images", flush=True)
        cond_seconds[cid] = round(time.perf_counter() - c0, 3)

    condition_reports: list[dict[str, Any]] = []
    for cid in selected:
        metrics = evaluate_condition_records(records_by_cond[cid], iou_thr=args.box_match_iou)
        condition_reports.append({
            "id": cid,
            "label": conditions_meta[cid]["label"],
            "description": conditions_meta[cid]["description"],
            **metrics,
        })
    summary_block = summarize_conditions(condition_reports)
    out = {
        "report_type": "insulator_robustness",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": {
            "weights": weights_name,
            "sha256": _sha256(Path(args.onnx)),
            "runtime": "onnxruntime (CPU)",
        },
        "dataset": {
            "source": "CPLID val（本地 YOLO-format 划分：50 张缺陷图 + 120 张正常图）",
            "images": len(files),
            "defect_images": sum(1 for r in records_by_cond[selected[0]]
                                 if any(g["class_name"] == "defect" for g in r["gts"])),
            "normal_images": sum(1 for r in records_by_cond[selected[0]]
                                 if not any(g["class_name"] == "defect" for g in r["gts"])),
            "gt_defect_boxes": gt_defect_boxes,
            "gt_insulator_boxes": gt_insulator_boxes,
            "note": "CPLID 缺陷部分含合成/扩增样本；本测试复用同一批验证图做合成图像退化。",
        },
        "config": {
            "imgsz": args.imgsz,
            "conf": args.conf,
            "critical_conf": args.critical_conf,
            "nms_iou": args.iou,
            "box_match_iou": args.box_match_iou,
            "seed": args.seed,
            "conditions": [
                {"id": cid, **conditions_meta[cid]} for cid in selected
            ],
        },
        "timing": {
            "load_seconds": round(load_seconds, 3),
            "by_condition_seconds": cond_seconds,
            "total_inference_seconds": round(sum(cond_seconds.values()), 3),
            "note": "包含读图、扰动生成、ONNX 推理与结果累计的墙钟（4 vCPU 主机 CPU，ONNX Runtime 单进程，其中噪声条件的高斯噪声生成占一定时间）；不同负载下会波动，不作时延 SLA 结论。",
        },
        "conditions": summary_block["conditions"],
        "summary": summary_block["summary"],
        "limitations": [
            "所有扰动均为对同一批 CPLID 验证图的合成图像退化，不是现场雨雾/高反光/不同相机数据。",
            "未在扰动数据上微调模型；指标反映固定运行点 conf=0.35 对退化的敏感度。",
            "缺陷框级 TP/FP/FN 采用 IoU 0.5 贪心匹配；图像级正常图误报只统计是否出现任意 defect 预测。",
            "CPLID 缺陷部分包含合成/真实混合图像，且样本量小（50 张缺陷图），不能代表现场泛化。",
            "所有巡检结果均需人工复核；本报告不是生产验收或安全认证。",
        ],
        "human_review_required": True,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "images": out["dataset"]["images"],
        "timing": out["timing"],
        "summary": out["summary"],
        "conditions": [{k: c.get(k) for k in (
            "id", "defect_images_flagged", "defect_image_recall", "normal_images_flagged",
            "box_precision", "box_recall", "box_f1", "predicted_defect_boxes")}
            for c in out["conditions"]],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
