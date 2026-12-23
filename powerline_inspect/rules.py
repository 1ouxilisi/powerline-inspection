"""确定性风险规则：把目标检测结果换算为走廊外部隐患分级。

坐标全部使用图像归一化坐标 [0,1]，不宣称地理米制距离。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# 外部隐患权重：重型/大型车辆最高，行人中等，自行车较低。
CLASS_WEIGHTS = {
    "truck": 1.00,
    "bus": 1.00,
    "car": 0.90,
    "van": 0.85,
    "tricycle": 0.80,
    "awning-tricycle": 0.80,
    "motor": 0.75,
    "pedestrian": 0.65,
    "people": 0.60,
    "bicycle": 0.40,
}

LEVEL_ORDER = {"info": 0, "warn": 1, "critical": 2}

# score >= critical 阈值 / warn 阈值；低于 warn 但仍命中走廊缓冲区的为 info。
DEFAULT_CRITICAL_SCORE = 70.0
DEFAULT_WARN_SCORE = 40.0
DEFAULT_MIN_PROXIMITY = 0.05
DEFAULT_CONF = 0.25


def load_corridor(path: str | Path) -> dict[str, Any]:
    """读取走廊配置 JSON；polygon 为归一化坐标点列表。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    polygon = data.get("polygon")
    if not isinstance(polygon, list) or len(polygon) < 3:
        raise ValueError("corridor polygon 至少需要 3 个归一化坐标点")
    for point in polygon:
        if not (isinstance(point, list) and len(point) == 2):
            raise ValueError("polygon 每个点必须是 [x, y]")
        x, y = point
        if not (0.0 <= float(x) <= 1.0 and 0.0 <= float(y) <= 1.0):
            raise ValueError("polygon 坐标必须在 0..1 内")
    data["polygon"] = [[float(x), float(y)] for x, y in polygon]
    return data


def risk_level(score: float, *, critical: float = DEFAULT_CRITICAL_SCORE,
               warn: float = DEFAULT_WARN_SCORE) -> str:
    if score >= critical:
        return "critical"
    if score >= warn:
        return "warn"
    return "info"


def _polygon_distance(center_x_px: float, center_y_px: float,
                      polygon_norm: list[list[float]],
                      width: int, height: int) -> tuple[bool, float]:
    """返回 (是否在走廊内, 到走廊边界的像素距离绝对值)。"""
    pts = np.array(
        [[float(x) * width, float(y) * height] for x, y in polygon_norm],
        dtype=np.float32,
    )
    signed = cv2.pointPolygonTest(
        pts.reshape(-1, 1, 2), (float(center_x_px), float(center_y_px)), True
    )
    return bool(signed >= 0), abs(float(signed))


def evaluate_detections(
    detections: list[dict[str, Any]],
    corridor_norm: list[list[float]],
    width: int,
    height: int,
    *,
    buffer_ratio: float = 0.12,
    buffer_m: float = 10.0,
    gsd_cm_per_px: float | None = None,
    min_conf: float = DEFAULT_CONF,
    min_proximity: float = DEFAULT_MIN_PROXIMITY,
    critical: float = DEFAULT_CRITICAL_SCORE,
    warn: float = DEFAULT_WARN_SCORE,
) -> list[dict[str, Any]]:
    """对检测结果逐条分级。

    detection 形如:
      {"class_name": "truck", "confidence": 0.71, "bbox": [x1,y1,x2,y2]}  # 像素坐标

    传入 gsd_cm_per_px 时按米制缓冲区（buffer_m）计算；否则使用图像宽度比例
    buffer_ratio 的归一化代理缓冲区。GSD 必须由调用方标定，本函数不做验证。
    """
    if width <= 0 or height <= 0:
        raise ValueError("width/height 必须为正数")
    if gsd_cm_per_px is not None and float(gsd_cm_per_px) <= 0:
        raise ValueError("gsd_cm_per_px 必须为正数")
    if buffer_m <= 0:
        raise ValueError("buffer_m 必须为正数")
    if gsd_cm_per_px is not None:
        buffer_px = max(1.0, float(buffer_m) * 100.0 / float(gsd_cm_per_px))
    else:
        buffer_px = max(1.0, float(buffer_ratio) * float(width))
    events: list[dict[str, Any]] = []

    for det in detections:
        cls = str(det.get("class_name", "")).strip().lower()
        weight = CLASS_WEIGHTS.get(cls)
        conf = float(det.get("confidence", 0.0))
        if weight is None or conf < min_conf:
            continue
        x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        inside, boundary_dist_px = _polygon_distance(cx, cy, corridor_norm, width, height)

        if inside:
            proximity = 1.0
            edge_dist_px = 0.0
        else:
            # 用目标半个短边抵扣，避免大车中心在界外但车身已压线的漏报。
            edge_dist_px = max(0.0, boundary_dist_px - 0.5 * min(bw, bh))
            proximity = max(0.0, 1.0 - edge_dist_px / buffer_px)

        if proximity < min_proximity:
            continue

        score = round(100.0 * float(weight) * float(conf) * float(proximity), 1)
        level = risk_level(score, critical=critical, warn=warn)
        if inside:
            reason = "目标中心位于线路走廊内"
        elif proximity >= 0.5:
            reason = "目标位于走廊缓冲区近端"
        else:
            reason = "目标位于走廊缓冲区远端"
        event = {
            "class_name": cls,
            "confidence": round(conf, 4),
            "bbox_px": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "center_norm": [round(cx / width, 4), round(cy / height, 4)],
            "inside_corridor": inside,
            "boundary_distance_ratio": round(boundary_dist_px / float(width), 4),
            "edge_distance_m": (
                round(edge_dist_px * float(gsd_cm_per_px) / 100.0, 2)
                if gsd_cm_per_px is not None else None
            ),
            "proximity": round(proximity, 4),
            "class_weight": weight,
            "risk_score": score,
            "level": level,
            "reason": reason,
        }
        events.append(event)

    events.sort(key=lambda e: (-e["risk_score"], -e["confidence"]))
    return events


def summarize_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"critical": 0, "warn": 0, "info": 0}
    for event in events:
        counts[event["level"]] = counts.get(event["level"], 0) + 1
    max_level = "none"
    for level in ("critical", "warn", "info"):
        if counts.get(level, 0) > 0:
            max_level = level
            break
    return {
        "total": len(events),
        "counts": counts,
        "max_level": max_level,
        "top_events": events[:5],
    }