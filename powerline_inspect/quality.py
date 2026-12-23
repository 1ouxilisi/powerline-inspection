"""图像质量前置检查（确定性规则，不依赖模型权重）。

只给出可复核的提示，不自动拦截，也不把质量指标当成检测精度。
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

DEFAULT_MIN_SIDE = 480
DEFAULT_BLUR_THRESHOLD = 50.0
DEFAULT_DARK_MEAN = 35.0
DEFAULT_BRIGHT_MEAN = 220.0
DEFAULT_BAD_FRACTION = 0.75

WARNING_LABELS = {
    "low_resolution": "低分辨率",
    "blur": "疑似模糊",
    "underexposed": "疑似欠曝",
    "overexposed": "疑似过曝",
}


def quality_label(code: str) -> str:
    return WARNING_LABELS.get(code, code)


def assess_image_quality(
    image: np.ndarray,
    *,
    min_side: int = DEFAULT_MIN_SIDE,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    dark_mean: float = DEFAULT_DARK_MEAN,
    bright_mean: float = DEFAULT_BRIGHT_MEAN,
    bad_fraction: float = DEFAULT_BAD_FRACTION,
) -> dict[str, Any]:
    """评估单张 BGR 图像的分辨率、清晰度与曝光。

    阈值是工程初值，仅用于提示人工优先查看，不代表现场质量标准。
    """
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError("image 不能为空")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("image 维度不合法")
    h, w = gray.shape[:2]
    scale = min(1.0, 1024.0 / float(max(h, w)))
    sample = gray
    if scale < 1.0:
        sample = cv2.resize(
            gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    lap_var = float(cv2.Laplacian(sample, cv2.CV_64F).var())
    mean_luma = float(sample.mean())
    dark_fraction = float((sample < 30).mean())
    bright_fraction = float((sample > 245).mean())

    warnings: list[dict[str, str]] = []
    if min(w, h) < min_side:
        warnings.append({
            "code": "low_resolution",
            "message": f"短边 {min(w, h)} px 低于建议值 {min_side} px",
        })
    if lap_var < blur_threshold:
        warnings.append({
            "code": "blur",
            "message": f"拉普拉斯方差 {lap_var:.1f} 低于阈值 {blur_threshold:.0f}",
        })
    if mean_luma < dark_mean or dark_fraction > bad_fraction:
        warnings.append({
            "code": "underexposed",
            "message": f"平均亮度 {mean_luma:.1f}，暗像素占比 {dark_fraction:.2f}",
        })
    if mean_luma > bright_mean or bright_fraction > bad_fraction:
        warnings.append({
            "code": "overexposed",
            "message": f"平均亮度 {mean_luma:.1f}，亮像素占比 {bright_fraction:.2f}",
        })

    return {
        "status": "warn" if warnings else "ok",
        "warnings": warnings,
        "warning_codes": [w["code"] for w in warnings],
        "metrics": {
            "width": w,
            "height": h,
            "laplacian_var": round(lap_var, 2),
            "mean_luma": round(mean_luma, 2),
            "dark_fraction": round(dark_fraction, 4),
            "bright_fraction": round(bright_fraction, 4),
        },
        "thresholds": {
            "min_side": min_side,
            "blur_threshold": blur_threshold,
            "dark_mean": dark_mean,
            "bright_mean": bright_mean,
            "bad_fraction": bad_fraction,
        },
        "advisory_only": True,
        "scope_note": "规则性前置质量提示，阈值未按现场数据校准，不替代人工复核。",
    }


def assess_image_path(image_path: str, **kwargs: Any) -> dict[str, Any]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    return assess_image_quality(image, **kwargs)