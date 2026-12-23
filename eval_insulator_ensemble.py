#!/usr/bin/env python3
"""在完整 CPLID val 上核对全图+切片融合运行点，并做 overlap 敏感性检查。

输出 docs/cplid_ensemble_val.json（仓库不保存 170 张标注图）。
注意：融合配置与阈值均在同一个 170 张验证集上选择，没有独立测试集；
overlap 敏感性用于暴露小缺陷检出对切片几何的脆弱性，不能把结果当泛化结论。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from powerline_inspect.ensemble import (
    box_iou,
    fuse_insulator_detections,
    tile_windows,
)
from powerline_inspect.inference import load_model, predict_boxes_with_model

ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGES = "/home/user/Doubao/chats/38460609917498626/.cache/cplid_yolo/images/val"
DEFAULT_LABELS = "/home/user/Doubao/chats/38460609917498626/.cache/cplid_yolo/labels/val"
DEFAULT_ONNX = "/home/user/Doubao/chats/38460609917498626/.cache/weights/cplid_y11n_640.onnx"
SENSITIVITY_IDS = ["036", "055", "018", "164", "238", "3366"]
SENSITIVITY_OVERLAPS = [0.20, 0.25, 0.30, 0.32, 0.35, 0.40]


def gt_defect_boxes(labels_dir: Path, stem: str) -> list[list[float]]:
    boxes: list[list[float]] = []
    path = labels_dir / f"{stem}.txt"
    if not path.exists():
        return boxes
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0] == "1":
            cx, cy, w, h = map(float, parts[1:])
            boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return boxes


def predict_with_overlap(model, image: np.ndarray, overlap: float) -> int:
    h, w = image.shape[:2]
    full, _ = predict_boxes_with_model(
        model, image, imgsz=640, conf=0.05, iou=0.7,
    )
    tile_dets = []
    for win in tile_windows(w, h, rows=2, cols=2, overlap=overlap):
        tile = image[win["y0"]:win["y1"], win["x0"]:win["x1"]]
        dets, _ = predict_boxes_with_model(
            model, tile, imgsz=640, conf=0.05, iou=0.7,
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
    defects, _, _ = fuse_insulator_detections(full, tile_dets)
    return len(defects)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=DEFAULT_ONNX)
    ap.add_argument("--images-dir", default=DEFAULT_IMAGES)
    ap.add_argument("--labels-dir", default=DEFAULT_LABELS)
    ap.add_argument("--baseline-report", default="docs/cplid_onnx_val_batch.json")
    ap.add_argument("--out", default="docs/cplid_ensemble_val.json")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--overlap", type=float, default=0.30)
    args = ap.parse_args()

    labels_dir = Path(args.labels_dir)
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            sys.executable, str(ROOT / "inspect_insulator_ensemble.py"),
            "--images-dir", args.images_dir, "--weights", args.onnx,
            "--out-dir", td, "--name", "cplid_onnx_ensemble_val",
            "--imgsz", "640", "--conf", str(args.conf),
            "--overlap", str(args.overlap),
        ]
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        elapsed = time.perf_counter() - t0
        report = json.loads(
            (Path(td) / "insulator_batch_report.json").read_text(encoding="utf-8")
        )
        item_reports = {
            p.stem.replace("_report", ""): json.loads(p.read_text(encoding="utf-8"))
            for p in (Path(td) / "items").glob("*_report.json")
        }

    all_ids = sorted(p.stem for p in Path(args.images_dir).glob("*.jpg"))
    gt_def = {stem: gt_defect_boxes(labels_dir, stem) for stem in all_ids}
    defect_imgs = {k for k, v in gt_def.items() if v}
    normal_imgs = set(all_ids) - defect_imgs

    tp = fp = fn = detected = normal_flagged = 0
    missed: list[str] = []
    flagged_normals: list[str] = []
    extra: dict[str, dict[str, int]] = {}
    predicted_boxes = 0
    for stem in all_ids:
        rep = item_reports[stem]
        # 文件名 stem 在报告里被安全化；按 item id 对应回原始 stem
        w, h = rep["image_size"]
        preds = []
        for e in rep["defect_events"]:
            b = e["bbox_px"]
            preds.append([b[0] / w, b[1] / h, b[2] / w, b[3] / h])
        gts = gt_def[stem]
        used: set[int] = set()
        t = f = 0
        for b in preds:
            best_j, best_iou = -1, 0.0
            for j, g in enumerate(gts):
                v = box_iou(b, g)
                if v > best_iou:
                    best_j, best_iou = j, v
            if best_j >= 0 and best_iou >= 0.5 and best_j not in used:
                used.add(best_j)
                t += 1
            else:
                f += 1
        tp += t
        fp += f
        fn += max(0, len(gts) - len(used))
        predicted_boxes += len(preds)
        if gts and t > 0:
            detected += 1
        if gts and t == 0:
            missed.append(stem)
        if not gts and preds:
            normal_flagged += 1
            flagged_normals.append(stem)
        if f > 0 or len(preds) > len(gts):
            extra[stem] = {
                "ground_truth": len(gts), "predicted": len(preds),
                "tp": t, "fp": f,
            }

    # overlap 敏感性：同一模型/同一融合规则，只改变 2×2 重叠比例
    model = load_model(args.onnx)
    base = Path(args.images_dir)
    sensitivity: dict[str, dict[str, int]] = {}
    for ov in SENSITIVITY_OVERLAPS:
        key = f"{ov:.2f}"
        sensitivity[key] = {}
        for stem in SENSITIVITY_IDS:
            img_path = base / f"{stem}.jpg"
            if not img_path.exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            sensitivity[key][stem] = predict_with_overlap(model, img, ov)

    baseline = json.loads((ROOT / args.baseline_report).read_text(encoding="utf-8"))
    bg = baseline["ground_truth_check"]
    result = {
        "weights": Path(args.onnx).name,
        "config": {
            "tiles": "2x2",
            "overlap": args.overlap,
            "imgsz": 640,
            "candidate_conf": 0.05,
            "final_conf": args.conf,
            "inference_iou": 0.7,
            "support_floor": 0.25,
            "min_support": 2,
            "mean_support_target": 0.50,
            "nms_iou": 0.50,
        },
        "wall_time_sec": round(elapsed, 1),
        "wall_ms_per_image": round(elapsed * 1000.0 / max(1, len(all_ids)), 1),
        "timing_scope": "包含读图、1 次全图 + 4 次切片 ONNX 推理、融合、标注图与 JSON 写入；4 vCPU 主机 CPU，不是边缘设备实测。",
        "ground_truth_check": {
            "defect_images": len(defect_imgs),
            "detected_defect_images": detected,
            "missed_defect_images": sorted(missed),
            "normal_images": len(normal_imgs),
            "normal_images_flagged": normal_flagged,
            "flagged_normal_images": sorted(flagged_normals),
            "defect_boxes": sum(len(v) for v in gt_def.values()),
            "predicted_defect_boxes": predicted_boxes,
            "true_positive_defect_boxes": tp,
            "false_positive_defect_boxes": fp,
            "false_negative_defect_boxes": fn,
            "extra_defect_boxes_by_image": extra,
        },
        "compared_to_baseline": {
            "file": args.baseline_report,
            "baseline": {
                "detected_defect_images": bg["detected_defect_images"],
                "normal_images_flagged": bg["normal_images_flagged"],
                "predicted_defect_boxes": bg["predicted_defect_boxes"],
                "true_positive_defect_boxes": bg["true_positive_defect_boxes"],
                "false_positive_defect_boxes": bg["false_positive_defect_boxes"],
                "missed_defect_images": bg["missed_defect_images"],
            },
            "delta_detected_defect_images": detected - bg["detected_defect_images"],
            "delta_false_positive_defect_boxes": fp - bg["false_positive_defect_boxes"],
        },
        "overlap_sensitivity": {
            "scope": "仅抽查 6 个关键样本（036/055/018/164/238/3366），值为融合后 defect 框数；同一 170 张验证集上选择 overlap=0.30，未设独立测试集。",
            "predicted_defect_boxes_by_overlap": sensitivity,
        },
        "scope_note": (
            "同一 170 张 CPLID 验证集既用于运行点扫描，也用于当前融合配置选择；没有独立测试集。"
            "overlap 敏感性显示 036/055 的检出会随切片几何在 0 与 1 之间翻转，因此不能把本页"
            "数值当作泛化精度或现场结论；默认批量入口仍保留单次整图基线，本融合仅作实验分支，"
            "所有结果均需人工复核。"
        ),
        "human_review_required": True,
    }
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()