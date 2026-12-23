"""全图 + 重叠切片缺陷检测融合（不依赖模型加载，便于单测）。

策略：
1. 全图推理保留 conf >= final_conf 的 defect / insulator 候选；
2. 2×2 重叠切片只补充 defect 候选，先做一次按类 NMS 去重；
3. 切片候选仅当满足「高置信多切片共识」或「全图已有同位置候选」时保留；
4. 将全图与获准切片 defect 合并后再做一次 NMS（默认 IoU 0.5）。
"""
from __future__ import annotations

from typing import Any

DEFAULT_FINAL_CONF = 0.35
DEFAULT_SUPPORT_FLOOR = 0.25
DEFAULT_MIN_SUPPORT = 2
DEFAULT_MEAN_SUPPORT = 0.50
DEFAULT_NMS_IOU = 0.5


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def tile_windows(
    width: int,
    height: int,
    *,
    rows: int = 2,
    cols: int = 2,
    overlap: float = 0.3,
) -> list[dict[str, Any]]:
    """返回覆盖整图的规则切片窗口（像素坐标，含重叠）。"""
    if width <= 0 or height <= 0:
        raise ValueError("width/height 必须为正数")
    if rows <= 0 or cols <= 0:
        raise ValueError("rows/cols 必须为正数")
    if not (0.0 <= overlap < 1.0):
        raise ValueError("overlap 必须在 [0, 1) 内")
    windows: list[dict[str, Any]] = []
    tile_w = width / cols
    tile_h = height / rows
    for r in range(rows):
        for c in range(cols):
            x0 = _clamp(int(round(c * tile_w - overlap * tile_w)), 0, width)
            y0 = _clamp(int(round(r * tile_h - overlap * tile_h)), 0, height)
            x1 = _clamp(int(round((c + 1) * tile_w + overlap * tile_w)), 0, width)
            y1 = _clamp(int(round((r + 1) * tile_h + overlap * tile_h)), 0, height)
            if x1 <= x0 or y1 <= y0:
                continue
            windows.append({
                "id": f"r{r}c{c}",
                "row": r,
                "col": c,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
            })
    return windows


def box_iou(a: list[float], b: list[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def nms_detections(
    detections: list[dict[str, Any]],
    *,
    iou_threshold: float = DEFAULT_NMS_IOU,
) -> list[dict[str, Any]]:
    """按 class_name 分组的贪心 NMS，保留置信度最高的框。"""
    kept: list[dict[str, Any]] = []
    by_class: dict[str, list[dict[str, Any]]] = {}
    for det in detections:
        by_class.setdefault(str(det.get("class_name", "")), []).append(det)
    for cls in sorted(by_class):
        group = sorted(by_class[cls], key=lambda d: -float(d.get("confidence", 0.0)))
        cls_kept: list[dict[str, Any]] = []
        for det in group:
            if all(
                box_iou(det["bbox"], other["bbox"]) < iou_threshold
                for other in cls_kept
            ):
                cls_kept.append(det)
        kept.extend(cls_kept)
    kept.sort(key=lambda d: (-float(d.get("confidence", 0.0)), str(d.get("class_name", ""))))
    return kept


def _defect(conf: float, bbox: list[float], **extra: Any) -> dict[str, Any]:
    item = {"class_name": "defect", "confidence": float(conf), "bbox": [float(v) for v in bbox]}
    item.update(extra)
    return item


def fuse_insulator_detections(
    full_detections: list[dict[str, Any]],
    tile_detections: list[dict[str, Any]],
    *,
    final_conf: float = DEFAULT_FINAL_CONF,
    support_floor: float = DEFAULT_SUPPORT_FLOOR,
    min_support: int = DEFAULT_MIN_SUPPORT,
    mean_support_target: float = DEFAULT_MEAN_SUPPORT,
    nms_iou: float = DEFAULT_NMS_IOU,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """融合全图与切片检测，返回 (defect_events, insulator_events, stats)。

    full_detections: 全图检测列表（class_name / confidence / bbox）
    tile_detections: 切片检测列表，额外带 tile（切片 id）
    """
    full_defects = [
        _defect(d["confidence"], d["bbox"], source="full")
        for d in full_detections
        if str(d.get("class_name", "")).lower() == "defect"
        and float(d.get("confidence", 0.0)) >= final_conf
    ]
    insulators = [
        {
            "class_name": "insulator",
            "confidence": float(d["confidence"]),
            "bbox": [float(v) for v in d["bbox"]],
        }
        for d in full_detections
        if str(d.get("class_name", "")).lower() == "insulator"
        and float(d.get("confidence", 0.0)) >= final_conf
    ]
    tile_defects = [
        _defect(
            d["confidence"], d["bbox"],
            tile=str(d.get("tile", "")),
            source="tiled",
        )
        for d in tile_detections
        if str(d.get("class_name", "")).lower() == "defect"
        and float(d.get("confidence", 0.0)) >= final_conf
    ]
    # 先对切片候选去重，避免同一框在重叠区域被重复计数
    candidates = nms_detections(tile_defects, iou_threshold=nms_iou)
    accepted: list[dict[str, Any]] = []
    for cand in candidates:
        support = [
            d for d in tile_defects
            if box_iou(cand["bbox"], d["bbox"]) >= nms_iou
            and float(d.get("confidence", 0.0)) >= support_floor
        ]
        support_tiles = {str(d.get("tile", "")) for d in support}
        support_confs = [float(d["confidence"]) for d in support]
        mean_support = (
            sum(support_confs) / len(support_confs) if support_confs else 0.0
        )
        full_support = any(
            box_iou(cand["bbox"], d["bbox"]) >= nms_iou for d in full_defects
        )
        consensus = (
            len(support_tiles) >= min_support
            and mean_support >= mean_support_target
        )
        if consensus or full_support:
            accepted.append(_defect(
                cand["confidence"], cand["bbox"], source="tiled",
                accepted_by=("consensus+full" if consensus and full_support
                             else "consensus" if consensus else "full_overlap"),
            ))
    merged = nms_detections(full_defects + accepted, iou_threshold=nms_iou)
    for det in merged:
        # 标记来源：全图与切片都支持时记录 full+tiled
        det["source"] = (
            "full+tiled"
            if any(
                box_iou(det["bbox"], a["bbox"]) >= nms_iou for a in accepted
            ) and any(
                box_iou(det["bbox"], f["bbox"]) >= nms_iou for f in full_defects
            )
            else det.get("source", "full")
        )
    stats = {
        "full_defect_candidates": len(full_defects),
        "tile_defect_candidates": len(tile_defects),
        "tile_defect_unique": len(candidates),
        "accepted_tile_defects": len(accepted),
        "rejected_tile_defects": len(candidates) - len(accepted),
        "fused_defect_boxes": len(merged),
    }
    return merged, insulators, stats