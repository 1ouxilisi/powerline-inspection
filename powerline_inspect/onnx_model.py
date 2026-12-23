"""轻量 YOLO11 ONNX Runtime 推理封装（返回与 Ultralytics Result 兼容的最小对象）。

用于让 `load_model("xxx.onnx")` 在无 PyTorch/Ultralytics 推理依赖的情况下也能工作：
- 预处理：BGR 原图 letterbox 到模型固定输入尺寸（RGB、/255、NCHW）；
- 后处理：YOLO11 输出 `[1, 4+nc, N]`（cxcywh + 类别分数）→ conf 过滤 → 分类别 NMS → 映射回原图坐标。
不作为高精度通用 ONNX 部署库：仅覆盖本项目导出的静态 batch=1 YOLO11 检测模型。
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PAD_VALUE = 114


def letterbox_bgr(img: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """把 BGR 图等比缩放并居中填充到 size×size；返回画布、缩放比、左/上填充像素。"""
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("输入图片为空")
    r = min(size / float(h), size / float(w))
    nw = max(1, int(round(w * r)))
    nh = max(1, int(round(h * r)))
    resized = img if (nw, nh) == (w, h) else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw = (size - nw) / 2.0
    dh = (size - nh) / 2.0
    left = int(round(dw - 0.1))
    top = int(round(dh - 0.1))
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def preprocess_bgr(img: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """BGR 原图 → (1,3,size,size) RGB float32 张量，以及回映射参数。"""
    canvas, r, left, top = letterbox_bgr(img, size)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])
    return tensor, r, left, top


def nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """单类别贪心 NMS（boxes 为 xyxy），返回保留索引。"""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def decode_yolo_output(
    output: np.ndarray,
    *,
    num_classes: int,
    conf: float = 0.25,
    iou: float = 0.7,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """解码 YOLO11 检测头输出 [1, 4+nc, N] → (xyxy, cls, score)（仍为 letterbox 坐标）。"""
    arr = np.asarray(output)
    if arr.ndim != 3 or arr.shape[0] != 1 or arr.shape[1] != 4 + num_classes:
        raise ValueError(
            f"ONNX 输出形状应为 (1, {4 + num_classes}, N)，实际为 {tuple(arr.shape)}"
        )
    pred = arr[0].T
    cls_scores = pred[:, 4:]
    cls_id = cls_scores.argmax(axis=1)
    score = cls_scores[np.arange(len(pred)), cls_id]
    mask = score >= float(conf)
    pred, cls_id, score = pred[mask], cls_id[mask], score[mask]
    boxes = np.empty((len(pred), 4), dtype=np.float32)
    boxes[:, 0] = pred[:, 0] - pred[:, 2] / 2.0
    boxes[:, 1] = pred[:, 1] - pred[:, 3] / 2.0
    boxes[:, 2] = pred[:, 0] + pred[:, 2] / 2.0
    boxes[:, 3] = pred[:, 1] + pred[:, 3] / 2.0

    kept: list[int] = []
    for c in np.unique(cls_id):
        idx = np.where(cls_id == c)[0]
        local = nms_indices(boxes[idx], score[idx], float(iou))
        kept.extend(int(idx[k]) for k in local)
    kept.sort(key=lambda k: float(score[k]), reverse=True)
    kept = kept[:max(0, int(max_det))]
    if not kept:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )
    order = np.array(kept, dtype=np.int64)
    return boxes[order], cls_id[order].astype(np.int64), score[order].astype(np.float32)


def scale_boxes_to_image(
    boxes: np.ndarray, *, r: float, left: int, top: int, width: int, height: int,
) -> np.ndarray:
    """把 letterbox 坐标系 xyxy 映射回原图并裁剪到图像范围。"""
    out = np.asarray(boxes, dtype=np.float32).copy()
    if out.size == 0:
        return out.reshape(0, 4)
    out[:, [0, 2]] = (out[:, [0, 2]] - float(left)) / float(r)
    out[:, [1, 3]] = (out[:, [1, 3]] - float(top)) / float(r)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(width))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(height))
    return out


class _Tensor:
    """最小 ndarray 包装：兼容 Ultralytics boxes 属性的 `.cpu().numpy()` 调用。"""

    def __init__(self, array: np.ndarray):
        self._array = array

    def cpu(self) -> "_Tensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._array


class _Boxes:
    def __init__(self, xyxy: np.ndarray, cls: np.ndarray, conf: np.ndarray):
        self.xyxy = _Tensor(xyxy)
        self.cls = _Tensor(cls)
        self.conf = _Tensor(conf)

    def __len__(self) -> int:
        return len(self.xyxy.numpy())


class _Result:
    def __init__(self, names: dict[int, str], boxes: _Boxes):
        self.names = names
        self.boxes = boxes


class OnnxYoloModel:
    """静态 batch=1 YOLO11 ONNX 模型：对外提供与 YOLO(...).predict 相同的结果形态。"""

    def __init__(self, onnx_path: str, *, providers: list[str] | None = None):
        import onnxruntime as ort  # 延迟导入：纯函数单测/CI 不需要 onnxruntime

        self.path = str(onnx_path)
        self.session = ort.InferenceSession(
            self.path, providers=providers or ["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        shape = list(inp.shape)
        if len(shape) != 4 or not all(isinstance(v, int) for v in shape[2:]):
            raise ValueError(f"仅支持静态输入形状的 ONNX 模型，实际为 {shape}")
        self._input_name = inp.name
        self.imgsz = int(shape[2])
        if int(shape[3]) != self.imgsz:
            raise ValueError(f"仅支持方形输入，实际为 {shape[2]}x{shape[3]}")
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        raw_names = meta.get("names")
        if not raw_names:
            raise ValueError("ONNX 元数据缺少 names，无法映射类别名")
        parsed = ast.literal_eval(raw_names)
        self.names = {int(k): str(v) for k, v in parsed.items()}
        self.num_classes = len(self.names)

    def predict(
        self,
        source: Any,
        *,
        imgsz: int | None = None,
        conf: float = 0.25,
        iou: float = 0.7,
        max_det: int = 300,
        verbose: bool = False,  # noqa: ARG002 - 兼容 Ultralytics 调用签名
    ) -> list[_Result]:
        if imgsz is not None and int(imgsz) != self.imgsz:
            raise ValueError(f"ONNX 模型固定输入 {self.imgsz}，收到 imgsz={imgsz}")
        if isinstance(source, (str, Path)):
            img = cv2.imread(str(source))
            if img is None:
                raise ValueError(f"无法读取图片: {source}")
        else:
            img = np.asarray(source)
            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError("source 需要是 BGR 三通道图片或图片路径")
        h, w = img.shape[:2]
        tensor, r, left, top = preprocess_bgr(img, self.imgsz)
        raw = self.session.run(None, {self._input_name: tensor})[0]
        boxes, cls, score = decode_yolo_output(
            raw, num_classes=self.num_classes, conf=conf, iou=iou, max_det=max_det,
        )
        if len(boxes):
            boxes = scale_boxes_to_image(boxes, r=r, left=left, top=top, width=w, height=h)
        return [_Result(dict(self.names), _Boxes(boxes, cls, score))]