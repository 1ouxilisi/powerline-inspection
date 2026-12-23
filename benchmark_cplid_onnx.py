#!/usr/bin/env python3
"""Benchmark the exported CPLID YOLO11n ONNX model on CPU with onnxruntime.

This measures host CPU single-image latency, not a real edge device / NPU /
Jetson benchmark. Preprocessing is letterbox resize to 640 with RGB input and
postprocessing is conf=0.35 + class-agnostic NMS (IoU=0.45).
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

IMGSZ = 640
CONF = 0.35
IOU = 0.45


def letterbox_rgb(path: str | Path, size: int = IMGSZ) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(size / w, size / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None, ...]


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = IOU) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a1 = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a2 = ((boxes[order[1:], 2] - boxes[order[1:], 0]) *
              (boxes[order[1:], 3] - boxes[order[1:], 1]))
        iou = inter / np.maximum(a1 + a2 - inter, 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def postprocess(out: np.ndarray, conf: float = CONF) -> dict[str, list[float]]:
    # (1, 6, 8400): 4 xywh + 2 class scores, already sigmoid
    pred = out[0].T
    cls_scores = pred[:, 4:]
    cls_id = cls_scores.argmax(axis=1)
    score = cls_scores[np.arange(len(pred)), cls_id]
    m = score >= conf
    pred, cls_id, score = pred[m], cls_id[m], score[m]
    boxes = np.empty((len(pred), 4), dtype=np.float32)
    boxes[:, 0] = pred[:, 0] - pred[:, 2] / 2
    boxes[:, 1] = pred[:, 1] - pred[:, 3] / 2
    boxes[:, 2] = pred[:, 0] + pred[:, 2] / 2
    boxes[:, 3] = pred[:, 1] + pred[:, 3] / 2
    keep = nms_boxes(boxes, score)
    res: dict[str, list[float]] = {"insulator": [], "defect": []}
    names = ["insulator", "defect"]
    for i in keep:
        res[names[int(cls_id[i])]].append(round(float(score[i]), 4))
    for k in res:
        res[k].sort(reverse=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="/home/user/Doubao/chats/38460609917498626/.cache/weights/cplid_y11n_640.onnx")
    ap.add_argument("--images", default="/home/user/Doubao/chats/38460609917498626/.cache/cplid_yolo/images/val")
    ap.add_argument("--out", default="docs/cplid_onnx_bench.json")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=30)
    args = ap.parse_args()

    onnx_path = Path(args.onnx).resolve()
    img_dir = Path(args.images)
    session_opts = ort.SessionOptions()
    session_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sessions = {}
    for threads in (1, 4):
        o = ort.SessionOptions()
        o.graph_optimization_level = session_opts.graph_optimization_level
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        sessions[threads] = ort.InferenceSession(str(onnx_path), sess_options=o, providers=["CPUExecutionProvider"])

    sample = letterbox_rgb(img_dir / "000.jpg")
    bench = {}
    for threads, sess in sessions.items():
        name = sess.get_inputs()[0].name
        for _ in range(args.warmup):
            sess.run(None, {name: sample})
        times = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            sess.run(None, {name: sample})
            times.append((time.perf_counter() - t0) * 1000)
        arr = np.array(times)
        bench[f"threads_{threads}"] = {
            "threads": threads,
            "runs": args.runs,
            "warmup": args.warmup,
            "mean_ms": round(float(arr.mean()), 2),
            "median_ms": round(float(np.median(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "min_ms": round(float(arr.min()), 2),
            "fps_batch1": round(1000.0 / float(arr.mean()), 1),
        }

    sess = sessions[4]
    name = sess.get_inputs()[0].name
    sanity = {}
    for stem in ["000", "010", "018", "0071", "0094", "123"]:
        p = img_dir / f"{stem}.jpg"
        if not p.exists():
            continue
        out = sess.run(None, {name: letterbox_rgb(p)})[0]
        det = postprocess(out)
        sanity[stem] = {
            "insulator": len(det["insulator"]),
            "defect": len(det["defect"]),
            "max_defect_conf": det["defect"][0] if det["defect"] else None,
        }

    cpu = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    report = {
        "project": "powerline-uav-inspection",
        "track": "B_insulator",
        "onnx": onnx_path.name,
        "onnx_size_mb": round(onnx_path.stat().st_size / 1024 / 1024, 2),
        "input": "1x3x640x640",
        "preprocess": "PIL RGB letterbox 640 + /255 + CHW",
        "postprocess": f"conf={CONF}, class-agnostic NMS IoU={IOU}",
        "onnxruntime": ort.__version__,
        "host": {"cpu": cpu, "logical_cpus": __import__("os").cpu_count(), "platform": platform.platform()},
        "benchmark": bench,
        "sanity": sanity,
        "notes": [
            "主机 CPU 单张批量 1 延迟，不代表 Jetson/瑞芯微等真实边缘设备或现场吞吐。",
            "延时不等于端到端巡检延迟；未计入图像解码、存储、告警上报。",
            "仅演示 CPLID 公开数据集模型，现场泛化仍需跨域复核集验证。",
        ],
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
