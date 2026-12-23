#!/usr/bin/env python3
"""轨道 A 走廊代理评估：VisDrone 风格验证集上的检测 mAP + 走廊事件匹配指标。

真实情况说明（可复现的防泄漏流程）：
- 旧项目训练只用了 300 张公开 VisDrone 验证集子集（ds/images/train），且旧指标的 100 张
  “验证集”（ds/images/val）与完整 548 张 VisDrone val 有重叠，并参与过模型选择。
- 因此本脚本支持传入 --train-images-dir / --legacy-val-images-dir，把完整 548 张按文件名
  分成 train_seen（300）/ legacy_val（100）/ clean_holdout（148），只有 clean_holdout
  是既未参与训练、也未用于旧验证的干净留出子集；train_seen 仅作为泄漏对照展示差距。

用法：
  python3 evaluate_corridor.py \
    --images-dir <VisDrone_dataset>/images/val \
    --labels-dir <VisDrone_dataset>/labels/val \
    --train-images-dir <uav2>/ds/images/train \
    --legacy-val-images-dir <uav2>/ds/images/val \
    --weights <uav_y11n_960_v31_best.pt> <uav_y11n_960_v31.onnx> \
    --out docs/corridor_val_eval.json

本脚本不依赖 Ultralytics 的验证器，AP 由本仓库纯 numpy 实现（class-aware 贪心匹配 + 101 点插值）；
推理仍复用项目现有 load_model（PyTorch 或 ONNX Runtime）。CPU 主机上的耗时只作量级参考。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from powerline_inspect.corridor_eval import (
    IOU_THRESHOLDS,
    SYNTHETIC_CORRIDOR_POLYGON,
    VISDRONE_CLASSES,
    build_event_records,
    evaluate_detection_map,
    load_yolo_labels,
    operating_point_metrics,
    summarize_event_records,
)
from powerline_inspect.inference import load_model, predict_boxes_with_model
from powerline_inspect.rules import (
    DEFAULT_CRITICAL_SCORE,
    DEFAULT_MIN_PROXIMITY,
    DEFAULT_WARN_SCORE,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="轨道 A 走廊代理：检测 mAP + 走廊事件评估")
    p.add_argument("--images-dir", required=True, help="评估图像目录（如 VisDrone_dataset/images/val）")
    p.add_argument("--labels-dir", default="", help="YOLO 标签目录（默认按 images/val -> labels/val 推断）")
    p.add_argument("--train-images-dir", default="", help="训练时用过的图像目录（按文件名标记 train_seen）")
    p.add_argument("--legacy-val-images-dir", default="", help="旧验证集图像目录（按文件名标记 legacy_val）")
    p.add_argument("--weights", nargs="+", required=True, help="一个或多个 .pt/.onnx 权重")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.001, help="推理保留框阈值（AP 需要低阈值，默认 0.001）")
    p.add_argument("--operating-conf", type=float, default=0.25, help="工作点与走廊事件阈值（默认 0.25）")
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU（默认 0.7）")
    p.add_argument("--event-iou", type=float, default=0.5, help="事件匹配 IoU（默认 0.5）")
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=4, help="PyTorch 推理批大小（ONNX 静态 batch=1，逐张）")
    p.add_argument("--stride", type=int, default=1, help="按排序后文件名每 stride 张取一张；默认 1=全部")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="最多评估多少张；0=不限")
    p.add_argument("--gsd-cm-per-px", type=float, default=5.0, help="走廊缓冲米制换算假设（默认 5.0）")
    p.add_argument("--buffer-m", type=float, default=8.0, help="走廊缓冲区米数假设（默认 8.0）")
    p.add_argument("--corridor-polygon", default="", help="可选 JSON 文件或内联 JSON 多边形；默认合成居中竖向带")
    p.add_argument("--out", default="docs/corridor_val_eval.json")
    return p.parse_args()


def _default_labels_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts)
    return images_dir.parent / "labels"


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"图像目录不存在: {directory}")
    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    return files


def _load_polygon(raw: str) -> tuple[list[list[float]], str]:
    if not raw:
        return [list(pt) for pt in SYNTHETIC_CORRIDOR_POLYGON], "synthetic fixed central band (not a real powerline corridor)"
    text = Path(raw).read_text(encoding="utf-8") if Path(raw).is_file() else raw
    data = json.loads(text)
    poly = data.get("polygon") if isinstance(data, dict) else data
    if not isinstance(poly, list) or len(poly) < 3:
        raise ValueError("corridor-polygon 至少需要 3 个点")
    return [[float(x), float(y)] for x, y in poly], "custom polygon from --corridor-polygon"


def _extract_result_dets(result: Any) -> tuple[dict[str, str], list[dict[str, Any]]]:
    names = {int(k): str(v) for k, v in result.names.items()}
    dets: list[dict[str, Any]] = []
    if result.boxes is not None and len(result.boxes) > 0:
        xyxy = result.boxes.xyxy.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        for box, c, p in zip(xyxy, cls, confs):
            dets.append({
                "class_name": names.get(int(c), str(int(c))),
                "confidence": float(p),
                "bbox": [float(v) for v in box],
            })
    return names, dets


def _run_model(
    weights: str,
    paths: Sequence[Path],
    *,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    batch_size: int,
) -> dict[str, Any]:
    name = os.path.basename(weights)
    t_load = time.perf_counter()
    model = load_model(weights)
    load_s = time.perf_counter() - t_load
    is_onnx = str(weights).lower().endswith(".onnx")
    all_dets: list[list[dict[str, Any]]] = []
    names: dict[str, str] = {}
    t0 = time.perf_counter()
    if is_onnx:
        for i, path in enumerate(paths):
            img = cv2.imread(str(path))
            if img is None:
                raise FileNotFoundError(f"无法读取图像: {path}")
            dets, meta = predict_boxes_with_model(
                model, img, weights_name=name, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,
            )
            if not names:
                names = {str(v): str(v) for v in meta.get("names", {}).values()}
            all_dets.append(dets)
            if (i + 1) % 25 == 0 or i + 1 == len(paths):
                print(f"  [onnx] {i + 1}/{len(paths)} images ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        bs = max(1, int(batch_size))
        for start in range(0, len(paths), bs):
            chunk = [str(p) for p in paths[start:start + bs]]
            results = model.predict(
                source=chunk, imgsz=imgsz, conf=conf, iou=iou,
                max_det=max_det, verbose=False,
            )
            if len(results) != len(chunk):
                raise RuntimeError(f"模型返回 {len(results)} 个结果，期望 {len(chunk)}")
            for r in results:
                n, dets = _extract_result_dets(r)
                if not names:
                    names = {str(v): str(v) for v in n.values()}
                all_dets.append(dets)
            done = min(start + bs, len(paths))
            if done % 50 < bs or done == len(paths):
                print(f"  [pt] {done}/{len(paths)} images ({time.perf_counter() - t0:.1f}s)", flush=True)
    infer_s = time.perf_counter() - t0
    return {
        "name": name,
        "weights": name,
        "backend": "onnxruntime" if is_onnx else "pytorch",
        "model_load_s": round(load_s, 2),
        "inference_seconds": round(infer_s, 2),
        "seconds_per_image": round(infer_s / max(1, len(paths)), 3),
        "class_names": [names.get(c, c) for c in VISDRONE_CLASSES],
        "predictions": all_dets,
    }


def _slice_indices(splits: Sequence[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {"all_images": list(range(len(splits)))}
    for key in ("train_seen", "legacy_val", "clean_holdout"):
        idx = [i for i, s in enumerate(splits) if s == key]
        if idx:
            out[key] = idx
    unseen = [i for i, s in enumerate(splits) if s in ("legacy_val", "clean_holdout")]
    if unseen:
        out["unseen_excluding_train"] = unseen
    return out


def _evaluate_model(
    model_data: dict[str, Any],
    records: Sequence[dict[str, Any]],
    event_records: Sequence[dict[str, Any]],
    slices: dict[str, list[int]],
    *,
    operating_conf: float,
    operating_iou: float,
    event_iou: float,
) -> dict[str, Any]:
    out_slices: dict[str, Any] = {}
    for slice_name, idxs in slices.items():
        recs = [records[i] for i in idxs]
        evs = [event_records[i] for i in idxs]
        det = evaluate_detection_map(recs, VISDRONE_CLASSES, IOU_THRESHOLDS)
        op = operating_point_metrics(recs, conf_thr=operating_conf, iou_thr=operating_iou)
        ev = summarize_event_records(evs, iou_thr=event_iou)
        out_slices[slice_name] = {
            "images": len(recs),
            "gt_instances": det["gt_instances"],
            "detection": det,
            "operating_point": op,
            "corridor_events": ev,
        }
    return {
        "name": model_data["name"],
        "weights": model_data["weights"],
        "backend": model_data["backend"],
        "model_load_s": model_data["model_load_s"],
        "inference_seconds": model_data["inference_seconds"],
        "seconds_per_image": model_data["seconds_per_image"],
        "class_names": model_data["class_names"],
        "eval_slices": out_slices,
    }


def _comparison(models: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """对比模型的 clean_holdout 与 legacy_val 指标（若有）。"""
    out: dict[str, Any] = {}
    if len(models) < 2:
        return out
    by_name = {m["name"]: m for m in models}
    base = models[0]
    for other in models[1:]:
        diff: dict[str, Any] = {"base": base["name"], "other": other["name"]}
        for slice_name in ("clean_holdout", "legacy_val", "unseen_excluding_train"):
            a = base["eval_slices"].get(slice_name)
            b = other["eval_slices"].get(slice_name)
            if not a or not b:
                continue
            diff[slice_name] = {
                "mAP50": {"base": a["detection"]["mAP50"], "other": b["detection"]["mAP50"],
                          "delta": round(b["detection"]["mAP50"] - a["detection"]["mAP50"], 4)},
                "mAP50_95": {"base": a["detection"]["mAP50_95"], "other": b["detection"]["mAP50_95"],
                             "delta": round(b["detection"]["mAP50_95"] - a["detection"]["mAP50_95"], 4)},
                "event_precision": {"base": a["corridor_events"]["precision"], "other": b["corridor_events"]["precision"],
                                    "delta": round(b["corridor_events"]["precision"] - a["corridor_events"]["precision"], 4)},
                "event_recall": {"base": a["corridor_events"]["recall"], "other": b["corridor_events"]["recall"],
                                 "delta": round(b["corridor_events"]["recall"] - a["corridor_events"]["recall"], 4)},
                "event_f1": {"base": a["corridor_events"]["f1"], "other": b["corridor_events"]["f1"],
                             "delta": round(b["corridor_events"]["f1"] - a["corridor_events"]["f1"], 4)},
            }
        out[f"{other['name']}_minus_{base['name']}"] = diff
    return out


def main() -> None:
    args = _parse_args()
    if args.conf > args.operating_conf:
        raise SystemExit("--conf 必须 <= --operating-conf，否则工作点/事件指标会缺少低分预测")
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir) if args.labels_dir else _default_labels_dir(images_dir)
    if not labels_dir.is_dir():
        raise SystemExit(f"标签目录不存在: {labels_dir}")
    all_paths = _list_images(images_dir)
    if not all_paths:
        raise SystemExit(f"图像目录为空: {images_dir}")
    if args.offset < 0 or args.stride < 1:
        raise SystemExit("--offset 必须 >=0 且 --stride 必须 >=1")
    selected = all_paths[args.offset::args.stride]
    if args.limit > 0:
        selected = selected[:args.limit]
    corridor_norm, polygon_note = _load_polygon(args.corridor_polygon)

    train_set = {p.name for p in _list_images(Path(args.train_images_dir))} if args.train_images_dir else set()
    legacy_set = {p.name for p in _list_images(Path(args.legacy_val_images_dir))} if args.legacy_val_images_dir else set()

    # 读取图像尺寸与标签（按文件名对应 .txt）
    widths: list[int] = []
    heights: list[int] = []
    gts_all: list[list[dict[str, Any]]] = []
    splits: list[str] = []
    missing_labels = 0
    for path in selected:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"无法读取图像: {path}")
        h, w = img.shape[:2]
        widths.append(w)
        heights.append(h)
        label_path = labels_dir / (path.stem + ".txt")
        if not label_path.is_file():
            missing_labels += 1
        gts_all.append(load_yolo_labels(label_path, w, h, VISDRONE_CLASSES))
        if train_set and path.name in train_set:
            splits.append("train_seen")
        elif legacy_set and path.name in legacy_set:
            splits.append("legacy_val")
        elif train_set or legacy_set:
            splits.append("clean_holdout")
        else:
            splits.append("all_unmarked")

    slices = _slice_indices(splits)
    print(f"images={len(selected)} (of {len(all_paths)}), missing_labels={missing_labels}, "
          f"slices={ {k: len(v) for k, v in slices.items()} }", flush=True)

    report: dict[str, Any] = {
        "report_type": "corridor_val_eval",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "VisDrone2019-DET val (local YOLO-format export)",
            "images_in_dir": len(all_paths),
            "images_evaluated": len(selected),
            "stride": args.stride,
            "offset": args.offset,
            "limit": args.limit,
            "selection": "sorted filename order with stride/offset/limit; default evaluates all images",
            "image_names_sha256": hashlib.sha256("\n".join(p.name for p in selected).encode()).hexdigest(),
            "label_missing": missing_labels,
            "gt_instances": sum(len(g) for g in gts_all),
            "split_counts": {k: len(v) for k, v in slices.items()},
            "split_rules": {
                "train_seen": "filename appears in --train-images-dir (used in old training subset)",
                "legacy_val": "filename appears in --legacy-val-images-dir (old 100-image val; used for old metrics/model selection)",
                "clean_holdout": "neither in train nor legacy val; primary unbiased slice",
                "unseen_excluding_train": "legacy_val + clean_holdout (not used in training, but legacy_val was used for model selection)",
            },
        },
        "config": {
            "imgsz": args.imgsz,
            "conf_low": args.conf,
            "nms_iou": args.iou,
            "max_det": args.max_det,
            "operating_conf": args.operating_conf,
            "operating_iou": 0.5,
            "event_match_iou": args.event_iou,
            "map_iou_thresholds": IOU_THRESHOLDS,
            "ap_interpolation": "101-point COCO-style, class-aware greedy matching",
        },
        "corridor_protocol": {
            "polygon": corridor_norm,
            "polygon_note": polygon_note,
            "gsd_cm_per_px": args.gsd_cm_per_px,
            "buffer_m": args.buffer_m,
            "min_proximity": DEFAULT_MIN_PROXIMITY,
            "critical_score": DEFAULT_CRITICAL_SCORE,
            "warn_score": DEFAULT_WARN_SCORE,
            "gt_event_definition": "target-class GT box with confidence=1.0 through the same evaluate_detections rules",
            "note": "VisDrone is traffic detection; corridor events are a synthetic geometry proxy, not real powerline defects or field risk.",
        },
        "models": [],
        "comparison": {},
        "limitations": [
            "VisDrone 是公开航拍交通目标检测数据集，不是电力巡检数据集；本评估只验证走廊代理规则与检测链路，不代表现场缺陷或跨域泛化。",
            "合成走廊为固定居中竖向带，全部图像共用同一归一化多边形与 GSD 5.0 cm/px、buffer 8.0 m 假设，不是任何真实线路的走廊或相机标定。",
            "完整 VisDrone val 548 张与旧项目 300 张训练子集重叠 300 张，旧验证 100 张也来自其中；因此只把 clean_holdout（148 张）作为主要留出指标，train_seen/legacy_val 仅作泄漏对照。",
            "clean_holdout 只有 148 张，部分稀有类别样本少，AP 与事件指标存在抽样波动；未做置信区间或多次重采样。",
            "AP 由本仓库纯 numpy 实现（class-aware 贪心匹配 + 101 点插值），与 Ultralytics 验证器的实现细节可能略有差异；数值只作本仓库口径下的可重复对照。",
            "延迟为主机 CPU（4 vCPU）上同进程推理，不是边缘设备或端到端服务延迟。",
            "所有结果仍要求人工复核，不能直接作为生产验收依据。",
        ],
        "human_review_required": True,
    }

    model_outputs: list[dict[str, Any]] = []
    for weights in args.weights:
        print(f"loading {os.path.basename(weights)} ...", flush=True)
        m = _run_model(
            weights, selected, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
            max_det=args.max_det, batch_size=args.batch_size,
        )
        print(f"  inference {m['inference_seconds']}s ({m['seconds_per_image']}s/image), "
              f"preds={sum(len(d) for d in m['predictions'])}", flush=True)
        records: list[dict[str, Any]] = []
        for i, path in enumerate(selected):
            records.append({
                "image": path.name,
                "width": widths[i],
                "height": heights[i],
                "split": splits[i],
                "gts": gts_all[i],
                "preds": m["predictions"][i],
            })
        event_records = build_event_records(
            records, corridor_norm,
            gsd_cm_per_px=args.gsd_cm_per_px, buffer_m=args.buffer_m,
            min_conf=args.operating_conf,
        )
        # 若未提供任何 split 目录，slices 里只有 all_images；仍把结果放在 all_images 口径下
        ev = _evaluate_model(
            m, records, event_records, slices,
            operating_conf=args.operating_conf, operating_iou=0.5,
            event_iou=args.event_iou,
        )
        model_outputs.append(ev)
        report["models"].append(ev)
        print("  metrics done", flush=True)

    report["comparison"] = _comparison(model_outputs)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    primary = "clean_holdout" if any("clean_holdout" in m["eval_slices"] for m in model_outputs) else "all_images"
    for m in model_outputs:
        s = m["eval_slices"].get(primary, {})
        if s:
            d, e = s["detection"], s["corridor_events"]
            print(f"{m['name']} [{primary}] images={s['images']} mAP50={d['mAP50']} "
                  f"mAP50-95={d['mAP50_95']} event P/R/F1={e['precision']}/{e['recall']}/{e['f1']}")
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
