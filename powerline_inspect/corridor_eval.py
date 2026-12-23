"""轨道 A 走廊代理的离线评估工具（纯 numpy / OpenCV 规则，不加载权重）。

包含三部分：
1. VisDrone 风格 YOLO 标签解析（class cx cy w h 归一化 -> 像素 xyxy）。
2. 目标检测指标：class-aware 贪心匹配、101 点插值 AP、mAP@0.5 / mAP@0.5:0.95 与工作点 P/R/F1。
3. 走廊事件代理指标：把真值框与模型框分别送入同一套 `evaluate_detections` 规则，
   按 class-aware IoU 贪心匹配统计事件级 TP/FP/FN 与图像级漏报/空图误报。

说明：VisDrone 是交通目标检测数据集，本模块评估的是“交通目标进入合成走廊”的代理任务，
不代表真实电力线路走廊、真实缺陷或现场泛化。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .rules import (
    CLASS_WEIGHTS,
    DEFAULT_CRITICAL_SCORE,
    DEFAULT_MIN_PROXIMITY,
    DEFAULT_WARN_SCORE,
    evaluate_detections,
)

VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

IOU_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]

# 合成评估走廊：固定居中竖向带，仅用于把“几何规则链”放到一整批公开图像上做可复现代理评估。
SYNTHETIC_CORRIDOR_POLYGON = [
    [0.38, 0.05], [0.62, 0.05], [0.60, 0.95], [0.40, 0.95],
]


def _round(value: float, ndigits: int = 4) -> float:
    return round(float(value), ndigits)


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """两个 xyxy 框的 IoU。"""
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def box_iou_matrix(a: Any, b: Any) -> np.ndarray:
    """批量 IoU 矩阵：a 为 N×4，b 为 M×4，返回 N×M。"""
    aa = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    bb = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(aa) == 0 or len(bb) == 0:
        return np.zeros((len(aa), len(bb)), dtype=np.float64)
    ix1 = np.maximum(aa[:, None, 0], bb[None, :, 0])
    iy1 = np.maximum(aa[:, None, 1], bb[None, :, 1])
    ix2 = np.minimum(aa[:, None, 2], bb[None, :, 2])
    iy2 = np.minimum(aa[:, None, 3], bb[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, aa[:, 2] - aa[:, 0]) * np.maximum(0.0, aa[:, 3] - aa[:, 1])
    area_b = np.maximum(0.0, bb[:, 2] - bb[:, 0]) * np.maximum(0.0, bb[:, 3] - bb[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def load_yolo_labels(
    label_path: str | Path,
    width: int,
    height: int,
    class_names: Sequence[str] = VISDRONE_CLASSES,
) -> list[dict[str, Any]]:
    """解析 YOLO 标签（`cls cx cy w h`，归一化），返回像素 xyxy 框列表。"""
    if width <= 0 or height <= 0:
        raise ValueError("width/height 必须为正数")
    path = Path(label_path)
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        except ValueError:
            continue
        if not (0 <= cls_id < len(class_names)):
            continue
        x1 = max(0.0, (cx - bw / 2.0) * width)
        y1 = max(0.0, (cy - bh / 2.0) * height)
        x2 = min(float(width), (cx + bw / 2.0) * width)
        y2 = min(float(height), (cy + bh / 2.0) * height)
        if x2 <= x1 or y2 <= y1:
            continue
        out.append({
            "class_name": str(class_names[cls_id]),
            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
        })
    return out


def greedy_match(
    preds: Sequence[dict[str, Any]],
    gts: Sequence[dict[str, Any]],
    iou_thr: float = 0.5,
    *,
    box_key: str = "bbox",
) -> dict[str, Any]:
    """class-aware 贪心匹配：preds 按 confidence 降序，每个 GT 最多匹配一次。

    返回 {"matched_pred_indices": [...], "matched_gt_indices": [...],
          "tp": int, "fp": int, "fn": int}。
    """
    order = sorted(range(len(preds)), key=lambda i: -float(preds[i].get("confidence", 0.0)))
    used_gt: set[int] = set()
    matched_pred: list[int] = []
    matched_gt: list[int] = []
    for pi in order:
        pred = preds[pi]
        cls = str(pred.get("class_name", ""))
        best_j = -1
        best_iou = float(iou_thr)
        for gj, gt in enumerate(gts):
            if gj in used_gt or str(gt.get("class_name", "")) != cls:
                continue
            iou = box_iou(pred[box_key], gt[box_key])
            if iou >= best_iou and (best_j < 0 or iou > best_iou):
                best_j = gj
                best_iou = iou
        if best_j >= 0:
            used_gt.add(best_j)
            matched_pred.append(pi)
            matched_gt.append(best_j)
    tp = len(matched_pred)
    return {
        "matched_pred_indices": matched_pred,
        "matched_gt_indices": matched_gt,
        "tp": tp,
        "fp": len(preds) - tp,
        "fn": len(gts) - tp,
    }


def compute_ap(recalls: Sequence[float], precisions: Sequence[float]) -> float:
    """101 点 COCO 风格插值 AP（recall 非递减，precision 同步记录）。"""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], np.asarray(recalls, dtype=np.float64), [1.0]))
    mpre = np.concatenate(([1.0], np.asarray(precisions, dtype=np.float64), [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    thresholds = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(mrec, thresholds, side="left")
    idx = np.clip(idx, 0, len(mpre) - 1)
    return float(np.mean(mpre[idx]))


def _prepare_class_tables(
    records: Sequence[dict[str, Any]], class_name: str
) -> tuple[list[tuple[float, int, np.ndarray]], dict[int, int], int]:
    """为某一类别准备全局按置信度排序的预测表与每图 GT 数。"""
    gts_by_image: dict[int, np.ndarray] = {}
    total_gt = 0
    flat: list[tuple[float, int, np.ndarray]] = []
    for img_idx, rec in enumerate(records):
        gts = [g["bbox"] for g in rec.get("gts", []) if g.get("class_name") == class_name]
        gt_arr = np.asarray(gts, dtype=np.float64).reshape(-1, 4)
        gts_by_image[img_idx] = gt_arr
        total_gt += len(gt_arr)
        preds = [p for p in rec.get("preds", []) if p.get("class_name") == class_name]
        if not preds:
            continue
        pb = np.asarray([p["bbox"] for p in preds], dtype=np.float64).reshape(-1, 4)
        confs = np.asarray([float(p["confidence"]) for p in preds], dtype=np.float64)
        iou = box_iou_matrix(pb, gt_arr)
        order = np.argsort(-confs, kind="stable")
        for i in order:
            flat.append((float(confs[i]), img_idx, iou[i]))
    flat.sort(key=lambda item: -item[0])
    return flat, gts_by_image, total_gt


def evaluate_detection_map(
    records: Sequence[dict[str, Any]],
    class_names: Sequence[str] = VISDRONE_CLASSES,
    iou_thresholds: Sequence[float] = IOU_THRESHOLDS,
) -> dict[str, Any]:
    """计算 class-aware mAP@0.5、mAP@0.5:0.95 与每类 AP50。

    records 每项: {"preds": [{class_name, confidence, bbox}], "gts": [{class_name, bbox}]}。
    """
    per_class: dict[str, dict[str, float]] = {}
    aps_by_threshold: dict[str, list[float]] = {f"{t:.2f}": [] for t in iou_thresholds}
    for cls in class_names:
        flat, gts_by_image, total_gt = _prepare_class_tables(records, cls)
        if total_gt == 0:
            per_class[cls] = {"ap50": 0.0, "ap50_95": 0.0, "gt": 0}
            continue
        ap_for_cls: list[float] = []
        for thr in iou_thresholds:
            matched = {idx: np.zeros(len(arr), dtype=bool) for idx, arr in gts_by_image.items()}
            tp = fp = 0
            recalls: list[float] = []
            precisions: list[float] = []
            for _conf, img_idx, iou_row in flat:
                avail = ~matched[img_idx]
                if avail.any():
                    scores = np.where(avail & (iou_row >= thr), iou_row, -1.0)
                    best = int(np.argmax(scores))
                    if scores[best] >= thr:
                        matched[img_idx][best] = True
                        tp += 1
                    else:
                        fp += 1
                else:
                    fp += 1
                recalls.append(tp / float(total_gt))
                precisions.append(tp / float(tp + fp))
            ap = compute_ap(recalls, precisions)
            ap_for_cls.append(ap)
            aps_by_threshold[f"{thr:.2f}"].append(ap)
        per_class[cls] = {
            "ap50": _round(ap_for_cls[0]),
            "ap50_95": _round(float(np.mean(ap_for_cls))),
            "gt": int(total_gt),
            "predictions": int(len(flat)),
        }
    map_by_threshold = {
        thr: _round(float(np.mean(vals))) if vals else 0.0
        for thr, vals in aps_by_threshold.items()
    }
    map50 = map_by_threshold.get("0.50", 0.0)
    map50_95 = _round(float(np.mean(list(map_by_threshold.values())))) if map_by_threshold else 0.0
    return {
        "mAP50": map50,
        "mAP50_95": map50_95,
        "map_by_iou": map_by_threshold,
        "per_class": per_class,
        "gt_instances": int(sum(int(v["gt"]) for v in per_class.values())),
        "predictions": int(sum(int(v.get("predictions", 0)) for v in per_class.values())),
    }


def operating_point_metrics(
    records: Sequence[dict[str, Any]],
    *,
    conf_thr: float = 0.25,
    iou_thr: float = 0.5,
    class_names: Sequence[str] = VISDRONE_CLASSES,
) -> dict[str, Any]:
    """指定工作点（conf/iou）下的微平均 P/R/F1 与每类计数。"""
    tp = fp = fn = 0
    per_class: dict[str, dict[str, int]] = {c: {"tp": 0, "fp": 0, "fn": 0} for c in class_names}
    total_pred = total_gt = 0
    for rec in records:
        preds = [p for p in rec.get("preds", []) if float(p.get("confidence", 0.0)) >= conf_thr]
        gts = list(rec.get("gts", []))
        total_pred += len(preds)
        total_gt += len(gts)
        match = greedy_match(preds, gts, iou_thr=iou_thr)
        for pi in match["matched_pred_indices"]:
            cls = preds[pi]["class_name"]
            if cls in per_class:
                per_class[cls]["tp"] += 1
        matched_pred_set = set(match["matched_pred_indices"])
        matched_gt_set = set(match["matched_gt_indices"])
        for pi, p in enumerate(preds):
            cls = p["class_name"]
            if pi not in matched_pred_set and cls in per_class:
                per_class[cls]["fp"] += 1
        for gi, g in enumerate(gts):
            cls = g["class_name"]
            if gi not in matched_gt_set and cls in per_class:
                per_class[cls]["fn"] += 1
        tp += match["tp"]
        fp += match["fp"]
        fn += match["fn"]
    precision = tp / float(tp + fp) if tp + fp else 0.0
    recall = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "conf": _round(conf_thr, 3),
        "iou": _round(iou_thr, 2),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": _round(precision),
        "recall": _round(recall),
        "f1": _round(f1),
        "total_predictions": total_pred,
        "total_gt": total_gt,
        "per_class": per_class,
    }


def gt_corridor_events(
    record: dict[str, Any],
    corridor_norm: Sequence[Sequence[float]],
    *,
    gsd_cm_per_px: float | None = 5.0,
    buffer_m: float = 8.0,
    min_conf: float = 0.25,
    min_proximity: float = DEFAULT_MIN_PROXIMITY,
    critical: float = DEFAULT_CRITICAL_SCORE,
    warn: float = DEFAULT_WARN_SCORE,
) -> list[dict[str, Any]]:
    """把真值框当作 confidence=1.0 的检测送入同一套规则，得到“真值走廊事件”。"""
    dets = [{
        "class_name": g["class_name"],
        "confidence": 1.0,
        "bbox": g["bbox"],
    } for g in record.get("gts", [])]
    return evaluate_detections(
        dets, corridor_norm, int(record["width"]), int(record["height"]),
        gsd_cm_per_px=gsd_cm_per_px, buffer_m=buffer_m,
        min_conf=min_conf, min_proximity=min_proximity,
        critical=critical, warn=warn,
    )


def pred_corridor_events(
    record: dict[str, Any],
    corridor_norm: Sequence[Sequence[float]],
    *,
    gsd_cm_per_px: float | None = 5.0,
    buffer_m: float = 8.0,
    min_conf: float = 0.25,
    min_proximity: float = DEFAULT_MIN_PROXIMITY,
    critical: float = DEFAULT_CRITICAL_SCORE,
    warn: float = DEFAULT_WARN_SCORE,
) -> list[dict[str, Any]]:
    return evaluate_detections(
        list(record.get("preds", [])), corridor_norm,
        int(record["width"]), int(record["height"]),
        gsd_cm_per_px=gsd_cm_per_px, buffer_m=buffer_m,
        min_conf=min_conf, min_proximity=min_proximity,
        critical=critical, warn=warn,
    )


def build_event_records(
    records: Sequence[dict[str, Any]],
    corridor_norm: Sequence[Sequence[float]] = SYNTHETIC_CORRIDOR_POLYGON,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """对每条记录预计算 GT 事件与预测事件（同一套规则、同一几何参数）。"""
    out = []
    for rec in records:
        out.append({
            "gt_events": gt_corridor_events(rec, corridor_norm, **kwargs),
            "pred_events": pred_corridor_events(rec, corridor_norm, **kwargs),
        })
    return out


def _event_box(event: dict[str, Any]) -> dict[str, Any]:
    return {
        "class_name": event["class_name"],
        "confidence": event.get("confidence", 0.0),
        "bbox": event["bbox_px"],
    }


def _level_counts(events: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts = {"critical": 0, "warn": 0, "info": 0}
    for e in events:
        counts[e["level"]] = counts.get(e["level"], 0) + 1
    return counts


def summarize_event_records(
    event_records: Sequence[dict[str, Any]],
    *,
    iou_thr: float = 0.5,
    class_names: Sequence[str] = VISDRONE_CLASSES,
) -> dict[str, Any]:
    """事件级 class-aware 贪心匹配，返回 TP/FP/FN、P/R/F1、图像级漏报与空图误报。"""
    tp = fp = fn = 0
    gt_total = pred_total = 0
    per_class = {c: {"gt": 0, "pred": 0, "tp": 0} for c in class_names}
    gt_images = hit_images = 0
    clean_images = clean_flagged = 0
    for rec in event_records:
        g_events = list(rec.get("gt_events", []))
        p_events = list(rec.get("pred_events", []))
        gt_total += len(g_events)
        pred_total += len(p_events)
        for g in g_events:
            if g["class_name"] in per_class:
                per_class[g["class_name"]]["gt"] += 1
        for p in p_events:
            if p["class_name"] in per_class:
                per_class[p["class_name"]]["pred"] += 1
        match = greedy_match(
            [_event_box(e) for e in p_events],
            [_event_box(e) for e in g_events],
            iou_thr=iou_thr,
        )
        tp += match["tp"]
        fp += match["fp"]
        fn += match["fn"]
        for pi in match["matched_pred_indices"]:
            cls = p_events[pi]["class_name"]
            if cls in per_class:
                per_class[cls]["tp"] += 1
        if g_events:
            gt_images += 1
            if match["tp"] > 0:
                hit_images += 1
        else:
            clean_images += 1
            if p_events:
                clean_flagged += 1
    precision = tp / float(tp + fp) if tp + fp else 0.0
    recall = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "event_match_iou": _round(iou_thr, 2),
        "gt_events": gt_total,
        "pred_events": pred_total,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": _round(precision),
        "recall": _round(recall),
        "f1": _round(f1),
        "gt_level_counts": _level_counts([e for r in event_records for e in r.get("gt_events", [])]),
        "pred_level_counts": _level_counts([e for r in event_records for e in r.get("pred_events", [])]),
        "per_class": per_class,
        "image_level": {
            "images_with_gt_events": gt_images,
            "images_with_gt_events_hit": hit_images,
            "image_recall": _round(hit_images / float(gt_images)) if gt_images else 0.0,
            "images_without_gt_events": clean_images,
            "clean_images_flagged": clean_flagged,
            "clean_image_false_alarm_rate": _round(clean_flagged / float(clean_images)) if clean_images else 0.0,
        },
    }


def evaluate_corridor_events(
    records: Sequence[dict[str, Any]],
    corridor_norm: Sequence[Sequence[float]] = SYNTHETIC_CORRIDOR_POLYGON,
    *,
    iou_thr: float = 0.5,
    class_names: Sequence[str] = VISDRONE_CLASSES,
    **rule_kwargs: Any,
) -> dict[str, Any]:
    """便捷入口：先构建事件再汇总（等价于 build_event_records + summarize_event_records）。"""
    event_records = build_event_records(records, corridor_norm, **rule_kwargs)
    return summarize_event_records(event_records, iou_thr=iou_thr, class_names=class_names)
