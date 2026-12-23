"""绝缘子 / 缺陷检测结果整理（不依赖模型加载，便于单测）。"""
from __future__ import annotations

from typing import Any

import cv2

DEFAULT_MIN_CONF = 0.35
DEFAULT_CRITICAL_CONF = 0.50


def evaluate_defect_detections(
    detections: list[dict[str, Any]],
    width: int,
    height: int,
    *,
    min_conf: float = DEFAULT_MIN_CONF,
    critical_conf: float = DEFAULT_CRITICAL_CONF,
) -> dict[str, Any]:
    """把 YOLO 检测转为缺陷巡检报告所需的缺陷/绝缘子列表与 summary。

    detection: {"class_name": "defect"|"insulator", "confidence": 0.87,
                "bbox": [x1, y1, x2, y2]}  # 像素坐标
    """
    if width <= 0 or height <= 0:
        raise ValueError("width/height 必须为正数")
    if not (0 < min_conf <= 1):
        raise ValueError("min_conf 必须在 (0, 1] 内")
    if not (min_conf <= critical_conf <= 1):
        raise ValueError("critical_conf 必须在 [min_conf, 1] 内")

    defects: list[dict[str, Any]] = []
    insulators: list[dict[str, Any]] = []
    for det in detections:
        cls = str(det.get("class_name", "")).strip().lower()
        conf = float(det.get("confidence", 0.0))
        if conf < min_conf or cls not in ("defect", "insulator"):
            continue
        x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
        if x2 <= x1 or y2 <= y1:
            continue
        item = {
            "class_name": cls,
            "confidence": round(conf, 4),
            "bbox_px": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        }
        if cls == "defect":
            level = "critical" if conf >= critical_conf else "warn"
            item.update({
                "risk_score": round(conf * 100.0, 1),
                "level": level,
                "reason": "模型预测为绝缘子缺陷候选，需人工复核",
            })
            defects.append(item)
        else:
            item.update({
                "risk_score": None,
                "level": "info",
                "reason": "检测到绝缘子串（正常候选，未判缺陷）",
            })
            insulators.append(item)

    defects.sort(key=lambda e: (-e["confidence"],))
    insulators.sort(key=lambda e: (-e["confidence"],))
    if any(e["level"] == "critical" for e in defects):
        max_level = "critical"
    elif defects:
        max_level = "warn"
    else:
        max_level = "none"
    return {
        "defect_events": defects,
        "insulator_events": insulators,
        "summary": {
            "defect_count": len(defects),
            "critical_count": sum(1 for e in defects if e["level"] == "critical"),
            "warn_count": sum(1 for e in defects if e["level"] == "warn"),
            "insulator_count": len(insulators),
            "max_defect_confidence": defects[0]["confidence"] if defects else None,
            "max_level": max_level,
            "min_conf": min_conf,
            "critical_conf": critical_conf,
        },
    }

def annotate_insulator_image(img: Any, report: dict[str, Any]) -> Any:
    """在已读取的 BGR 图像上绘制绝缘子与缺陷框（就地修改并返回）。"""
    for kind, color, events in (
        ("insulator", (120, 220, 120), report["insulator_events"]),
        ("defect", (0, 0, 255), report["defect_events"]),
    ):
        for e in events:
            x1, y1, x2, y2 = [int(round(v)) for v in e["bbox_px"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{kind} {e['confidence']:.2f} {e['level']}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            y_text = max(14, y1 - 5)
            cv2.rectangle(img, (x1, y_text - th - 4), (x1 + tw + 6, y_text + 2), color, -1)
            cv2.putText(img, label, (x1 + 3, y_text - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img

