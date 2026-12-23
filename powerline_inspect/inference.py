"""Ultralytics 推理与可视化（可选依赖在函数内导入）。"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .quality import assess_image_quality
from .rules import evaluate_detections, summarize_events

LEVEL_COLORS = {
    "critical": (0, 0, 255),   # BGR red
    "warn": (0, 140, 255),     # orange
    "info": (255, 170, 0),     # cyan-blue
}


def load_model(weights: str):
    """加载 YOLO 模型一次，供批处理多图复用；`.onnx` 走轻量 ONNX Runtime 封装。"""
    if str(weights).lower().endswith(".onnx"):
        from .onnx_model import OnnxYoloModel

        return OnnxYoloModel(str(weights))
    from ultralytics import YOLO

    return YOLO(weights)


def predict_with_model(
    model,
    image_path: str,
    *,
    weights_name: str = "",
    imgsz: int = 960,
    conf: float = 0.25,
    iou: float = 0.7,
    max_det: int = 300,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """用已加载模型推理单张图，返回检测列表与可写入报告的元数据。"""
    results = model.predict(
        source=image_path, imgsz=imgsz, conf=conf, iou=iou,
        max_det=max_det, verbose=False,
    )
    names: dict[int, str] = {}
    dets: list[dict[str, Any]] = []
    if results:
        r = results[0]
        names = {int(k): str(v) for k, v in r.names.items()}
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            for box, c, p in zip(xyxy, cls, confs):
                dets.append({
                    "class_name": names.get(int(c), str(int(c))),
                    "confidence": float(p),
                    "bbox": [float(v) for v in box],
                })
    meta = {
        "weights": weights_name,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "max_det": max_det,
        "names": names,
    }
    return dets, meta


def predict_boxes_with_model(
    model,
    image: Any,
    *,
    weights_name: str = "",
    imgsz: int = 640,
    conf: float = 0.05,
    iou: float = 0.7,
    max_det: int = 300,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """用已加载模型推理 BGR ndarray 或图像路径，返回检测列表与元数据。"""
    results = model.predict(
        source=image, imgsz=imgsz, conf=conf, iou=iou,
        max_det=max_det, verbose=False,
    )
    names: dict[int, str] = {}
    dets: list[dict[str, Any]] = []
    if results:
        r = results[0]
        names = {int(k): str(v) for k, v in r.names.items()}
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            for box, c, p in zip(xyxy, cls, confs):
                dets.append({
                    "class_name": names.get(int(c), str(int(c))),
                    "confidence": float(p),
                    "bbox": [float(v) for v in box],
                })
    meta = {
        "weights": weights_name,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "max_det": max_det,
        "names": names,
    }
    return dets, meta


def predict_detections(weights: str, image_path: str, *, imgsz: int = 960,
                       conf: float = 0.25, iou: float = 0.7,
                       max_det: int = 300) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """加载权重并推理一张图（单图入口，保持向后兼容）。"""
    import os

    model = load_model(weights)
    return predict_with_model(
        model, image_path, weights_name=os.path.basename(weights),
        imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,
    )


def annotate(image_path: str, events: list[dict[str, Any]],
             corridor_norm: list[list[float]]) -> np.ndarray:
    """绘制走廊多边形与分级框；标签用英文便于 OpenCV 渲染。"""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    h, w = img.shape[:2]
    overlay = img.copy()
    poly_px = np.array(
        [[int(float(x) * w), int(float(y) * h)] for x, y in corridor_norm],
        dtype=np.int32,
    ).reshape(-1, 1, 2)
    cv2.fillPoly(overlay, [poly_px], (0, 200, 255))
    cv2.addWeighted(overlay, 0.14, img, 0.86, 0, img)
    cv2.polylines(img, [poly_px], True, (0, 200, 255), 2)

    for event in events:
        x1, y1, x2, y2 = [int(round(v)) for v in event["bbox_px"]]
        color = LEVEL_COLORS.get(event["level"], (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{event['class_name']} {event['risk_score']:.0f} {event['level']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = max(14, y1 - 5)
        cv2.rectangle(img, (x1, y_text - th - 4), (x1 + tw + 6, y_text + 2),
                      color, -1)
        cv2.putText(img, label, (x1 + 3, y_text - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return img


def run_inspection(
    image_path: str,
    weights: str,
    corridor_norm: list[list[float]],
    out_dir: str,
    *,
    imgsz: int = 960,
    buffer_ratio: float = 0.12,
    buffer_m: float = 10.0,
    gsd_cm_per_px: float | None = None,
    model=None,
    weights_name: str | None = None,
    artifact_stem: str | None = None,
    image_label: str | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """推理 → 规则分级 → 保存标注图/JSON，返回报告 dict。

    传入 model 可复用已加载权重，避免批处理逐图重复加载。
    """
    import json
    from datetime import datetime
    from pathlib import Path

    if model is None:
        dets, meta = predict_detections(weights, image_path, imgsz=imgsz)
    else:
        label = weights_name or Path(weights).name
        dets, meta = predict_with_model(
            model, image_path, weights_name=label, imgsz=imgsz,
        )
    meta = dict(meta)
    meta["weights"] = Path(weights_name or meta.get("weights") or weights).name

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    h, w = img.shape[:2]
    events = evaluate_detections(
        dets, corridor_norm, w, h, buffer_ratio=buffer_ratio,
        buffer_m=buffer_m, gsd_cm_per_px=gsd_cm_per_px,
    )
    summary = summarize_events(events)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = artifact_stem or Path(image_path).stem
    annotated_path = out / f"{stem}_annotated.jpg"
    annotated = annotate(image_path, events, corridor_norm)
    cv2.imwrite(str(annotated_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    metric_mode = gsd_cm_per_px is not None
    scope_note = (
        "模型在 VisDrone 交通目标上训练，本页仅演示电力线路走廊外部隐患"
        "（车辆/人员/非机动车接近走廊）的检测与分级，不包含绝缘子、金具、"
        "鸟巢、导线断股等电力设备本体缺陷。"
    )
    if metric_mode:
        scope_note += (
            f" 当前按调用方提供的 GSD={gsd_cm_per_px} cm/px、缓冲区 {buffer_m} m "
            "换算边界距离；GSD 未做现场标定验证，仍不代表生产验收结论。"
        )
    else:
        scope_note += " 风险分为归一化像素代理分数，不代表地理米制距离或生产验收结论。"

    report = {
        "project": "powerline-uav-inspection",
        "task": "电力线路走廊外部隐患巡检（航拍目标检测代理任务）",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "image": image_label if image_label is not None else str(image_path),
        "image_size": [w, h],
        "context": context or {},
        "corridor": {
            "polygon_norm": corridor_norm,
            "mode": "metric_gsd" if metric_mode else "normalized_proxy",
            "buffer_ratio": buffer_ratio,
            "buffer_m": buffer_m if metric_mode else None,
            "gsd_cm_per_px": gsd_cm_per_px if metric_mode else None,
            "buffer_px": round(
                max(1.0, buffer_m * 100.0 / gsd_cm_per_px)
                if metric_mode else max(1.0, buffer_ratio * w), 1
            ),
        },
        "model": meta,
        "image_quality": assess_image_quality(img),
        "summary": summary,
        "events": events,
        "human_review_required": True,
        "scope_note": scope_note,
    }
    report_path = out / f"{stem}_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report["artifacts"] = {
        "annotated_image": str(annotated_path),
        "report_json": str(report_path),
    }
    return report