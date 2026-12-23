"""Ultralytics 推理与可视化（可选依赖在函数内导入）。"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .rules import evaluate_detections, summarize_events

LEVEL_COLORS = {
    "critical": (0, 0, 255),   # BGR red
    "warn": (0, 140, 255),     # orange
    "info": (255, 170, 0),     # cyan-blue
}


def predict_detections(weights: str, image_path: str, *, imgsz: int = 960,
                       conf: float = 0.25, iou: float = 0.7,
                       max_det: int = 300) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """用 YOLO 权重推理一张图，返回检测列表与模型元数据。"""
    from ultralytics import YOLO  # 延迟导入，便于只跑规则单测

    model = YOLO(weights)
    results = model.predict(
        source=image_path, imgsz=imgsz, conf=conf, iou=iou,
        max_det=max_det, verbose=False,
    )
    if not results:
        return [], {"weights": str(weights), "imgsz": imgsz, "conf": conf,
                    "iou": iou, "max_det": max_det, "names": {}}
    r = results[0]
    names = {int(k): str(v) for k, v in r.names.items()}
    dets: list[dict[str, Any]] = []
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
    meta = {"weights": str(weights), "imgsz": imgsz, "conf": conf,
            "iou": iou, "max_det": max_det, "names": names}
    return dets, meta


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
) -> dict[str, Any]:
    """推理 → 规则分级 → 保存标注图/JSON，返回报告 dict。"""
    import json
    from datetime import datetime
    from pathlib import Path

    dets, meta = predict_detections(weights, image_path, imgsz=imgsz)
    meta = dict(meta)
    meta["weights"] = Path(weights).name  # 报告不写本机绝对路径
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    h, w = img.shape[:2]
    events = evaluate_detections(
        dets, corridor_norm, w, h, buffer_ratio=buffer_ratio,
    )
    summary = summarize_events(events)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem
    annotated_path = out / f"{stem}_annotated.jpg"
    annotated = annotate(image_path, events, corridor_norm)
    cv2.imwrite(str(annotated_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    report = {
        "project": "powerline-uav-inspection",
        "task": "电力线路走廊外部隐患巡检（航拍目标检测代理任务）",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "image": str(image_path),
        "image_size": [w, h],
        "corridor": {
            "polygon_norm": corridor_norm,
            "buffer_ratio": buffer_ratio,
        },
        "model": meta,
        "summary": summary,
        "events": events,
        "human_review_required": True,
        "scope_note": (
            "模型在 VisDrone 交通目标上训练，本页仅演示电力线路走廊外部隐患"
            "（车辆/人员/非机动车接近走廊）的检测与分级，不包含绝缘子、金具、"
            "鸟巢、导线断股等电力设备本体缺陷。风险分为归一化像素代理分数，"
            "不代表地理米制距离或生产验收结论。"
        ),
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