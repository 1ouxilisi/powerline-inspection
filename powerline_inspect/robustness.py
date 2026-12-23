"""轨道 B 绝缘子缺陷 ONNX 模型的合成扰动鲁棒性测试（纯 numpy/OpenCV 辅助）。

用途：在固定运行点（conf=0.35 / critical_conf=0.50 / imgsz=640）下，对同一批
CPLID 验证集图像施加可复现的合成图像扰动，观察缺陷图检出与正常图误报如何变化。
明确边界：这些是合成扰动与同一批验证图，不是现场恶劣天气/跨相机数据，也不是鲁棒性训练；
所有结果仍需人工复核，不能当作生产验收或现场泛化声明。
"""
from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

from .corridor_eval import greedy_match

# (id, 中文标签, 说明)
CONDITIONS: list[tuple[str, str, str]] = [
    ("clean", "原图基线", "不做任何扰动，作为对照"),
    ("brightness_down", "亮度 ×0.65", "整体压暗，模拟阴影/欠曝"),
    ("brightness_up", "亮度 ×1.35", "整体提亮，模拟过曝/反光"),
    ("contrast_down", "对比度 ×0.60", "以灰度均值 128 为中心压缩对比度，模拟雾霾/低反差"),
    ("blur_sigma1", "高斯模糊 σ=1.0", "5×5 高斯核，模拟轻度失焦/抖动"),
    ("blur_sigma2", "高斯模糊 σ=2.0", "9×9 高斯核，模拟较强失焦/抖动"),
    ("jpeg_q30", "JPEG 压缩 Q=30", "重编码为 JPEG 质量 30 再解码，模拟回传压缩"),
    ("downscale_half", "降采样 0.5× 再放大", "先缩到原分辨率一半再双线性放大，模拟远距/低清"),
    ("noise_sigma12", "高斯噪声 σ=12", "零均值高斯噪声，模拟传感器噪声"),
]
CONDITION_IDS = [c[0] for c in CONDITIONS]


def _check_image(img: Any) -> np.ndarray:
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("img 必须是 H×W×3 的 BGR uint8 ndarray")
    if img.dtype != np.uint8:
        raise ValueError("img dtype 必须是 uint8")
    return img


def apply_condition(img: np.ndarray, name: str, seed: int = 0) -> np.ndarray:
    """对 BGR uint8 图像施加确定性扰动，返回新的 ndarray（不修改输入）。"""
    img = _check_image(img)
    if name == "clean":
        return img.copy()
    if name == "brightness_down":
        return cv2.convertScaleAbs(img, alpha=0.65, beta=0.0)
    if name == "brightness_up":
        return cv2.convertScaleAbs(img, alpha=1.35, beta=0.0)
    if name == "contrast_down":
        return cv2.convertScaleAbs(img, alpha=0.60, beta=128.0 * 0.40)
    if name == "blur_sigma1":
        return cv2.GaussianBlur(img, (5, 5), 1.0)
    if name == "blur_sigma2":
        return cv2.GaussianBlur(img, (9, 9), 2.0)
    if name == "jpeg_q30":
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 30])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("JPEG 解码失败")
        return decoded
    if name == "downscale_half":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if name == "noise_sigma12":
        rng = np.random.default_rng(int(seed))
        noise = rng.normal(0.0, 12.0, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    raise ValueError(f"未知扰动条件: {name}")


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def evaluate_condition_records(
    records: Sequence[dict[str, Any]],
    *,
    iou_thr: float = 0.5,
) -> dict[str, Any]:
    """汇总一个扰动条件下的图像级与缺陷框级指标。

    每条 record: {"id": str, "gts": [{class_name, bbox}], "defect_events": [{class_name, confidence, bbox_px}],
                 "insulator_count": int (可选)}。
    """
    defect_images: set[str] = set()
    normal_images: set[str] = set()
    flagged_images: set[str] = set()
    gt_defect_boxes = pred_defect_boxes = critical_defect_boxes = 0
    tp = fp = fn = 0
    insulator_total = 0
    with_events = 0
    for rec in records:
        rid = str(rec.get("id", ""))
        gts = list(rec.get("gts", []))
        gt_defects = [g for g in gts if g.get("class_name") == "defect"]
        if gt_defects:
            defect_images.add(rid)
        else:
            normal_images.add(rid)
        events = list(rec.get("defect_events", []))
        if events:
            flagged_images.add(rid)
            with_events += 1
        preds = [{
            "class_name": "defect",
            "confidence": float(e.get("confidence", 0.0)),
            "bbox": e["bbox_px"],
        } for e in events]
        gt_defect_boxes += len(gt_defects)
        pred_defect_boxes += len(preds)
        critical_defect_boxes += sum(1 for e in events if e.get("level") == "critical")
        insulator_total += int(rec.get("insulator_count", 0) or 0)
        match = greedy_match(preds, gt_defects, iou_thr=iou_thr)
        tp += match["tp"]
        fp += match["fp"]
        fn += match["fn"]
    precision = tp / float(tp + fp) if tp + fp else 0.0
    recall = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    detected = defect_images & flagged_images
    normal_flagged = normal_images & flagged_images
    missed = sorted(defect_images - flagged_images)
    return {
        "images": len(records),
        "defect_images": len(defect_images),
        "normal_images": len(normal_images),
        "defect_images_flagged": len(flagged_images & defect_images),
        "defect_image_recall": _round(len(detected) / float(len(defect_images))) if defect_images else 0.0,
        "missed_defect_images": missed,
        "normal_images_flagged": len(normal_flagged),
        "normal_flagged_ids": sorted(normal_flagged),
        "normal_image_false_alarm_rate": _round(len(normal_flagged) / float(len(normal_images))) if normal_images else 0.0,
        "images_with_any_defect_prediction": with_events,
        "gt_defect_boxes": gt_defect_boxes,
        "predicted_defect_boxes": pred_defect_boxes,
        "critical_defect_boxes": critical_defect_boxes,
        "box_iou_threshold": _round(iou_thr, 2),
        "box_tp": tp,
        "box_fp": fp,
        "box_fn": fn,
        "box_precision": _round(precision),
        "box_recall": _round(recall),
        "box_f1": _round(f1),
        "mean_insulator_count": _round(insulator_total / float(len(records))) if records else 0.0,
    }


def summarize_conditions(condition_reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """给每个扰动条件计算相对 clean 的变化，并找出最差条件。

    condition_reports 每项至少含 id 与 evaluate_condition_records 的字段。
    """
    if not condition_reports:
        return {}
    base = next((c for c in condition_reports if c.get("id") == "clean"), condition_reports[0])
    enriched: list[dict[str, Any]] = []
    for c in condition_reports:
        item = dict(c)
        if c is not base and "box_f1" in c:
            item["delta_vs_clean"] = {
                "defect_image_recall": _round(c["defect_image_recall"] - base["defect_image_recall"]),
                "normal_images_flagged": int(c["normal_images_flagged"] - base["normal_images_flagged"]),
                "box_precision": _round(c["box_precision"] - base["box_precision"]),
                "box_recall": _round(c["box_recall"] - base["box_recall"]),
                "box_f1": _round(c["box_f1"] - base["box_f1"]),
                "predicted_defect_boxes": int(c["predicted_defect_boxes"] - base["predicted_defect_boxes"]),
            }
        enriched.append(item)
    others = [c for c in enriched if c.get("id") != base.get("id") and "box_f1" in c]
    worst_recall = min(others, key=lambda c: (c["defect_image_recall"], c["box_f1"])) if others else base
    worst_f1 = min(others, key=lambda c: (c["box_f1"], c["defect_image_recall"])) if others else base
    worst_fa = max(others, key=lambda c: c["normal_images_flagged"]) if others else base
    return {
        "baseline_id": base.get("id"),
        "conditions": enriched,
        "summary": {
            "clean_defect_image_recall": base.get("defect_image_recall"),
            "clean_box_f1": base.get("box_f1"),
            "clean_normal_images_flagged": base.get("normal_images_flagged"),
            "worst_defect_image_recall": {"id": worst_recall.get("id"), "value": worst_recall.get("defect_image_recall")},
            "worst_box_f1": {"id": worst_f1.get("id"), "value": worst_f1.get("box_f1")},
            "worst_normal_images_flagged": {"id": worst_fa.get("id"), "value": worst_fa.get("normal_images_flagged")},
        },
    }
