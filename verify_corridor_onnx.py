#!/usr/bin/env python3
"""对照验证轨道 A（走廊外部隐患代理）的 PyTorch 与 ONNX 权重。

在 3 张 VisDrone 演示图上比较：
1) 检测框（同类 IoU>=0.5 贪心一对一匹配）、置信度差；
2) 走廊规则汇总（各自多边形 + manifest 的 GSD/buffer 假设值）；
3) 单张端到端推理调用延迟（含预处理/后处理，不含 HTTP/编码）。

输出 docs/corridor_onnx_verify.json；不把 ONNX 说成与 PyTorch 完全等价。
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from powerline_inspect.inference import load_model, predict_boxes_with_model
from powerline_inspect.rules import evaluate_detections, summarize_events

DEFAULT_ONNX = "/home/user/Doubao/chats/38456112823387650/uav2/repo_clone/uav_y11n_960_v31.onnx"
DEFAULT_PT = "/home/user/Doubao/chats/38456112823387650/uav2/repo_clone/uav_y11n_960_v31_best.pt"


def box_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def compare_detections(
    pt_dets: list[dict], onnx_dets: list[dict], *, iou_thr: float = 0.5,
) -> dict:
    pt_sorted = sorted(pt_dets, key=lambda d: -float(d["confidence"]))
    on_sorted = sorted(onnx_dets, key=lambda d: -float(d["confidence"]))
    used: set[int] = set()
    ious: list[float] = []
    conf_diffs: list[float] = []
    for det in pt_sorted:
        best = None
        for j, cand in enumerate(on_sorted):
            if j in used or cand["class_name"] != det["class_name"]:
                continue
            v = box_iou(det["bbox"], cand["bbox"])
            if v >= iou_thr and (best is None or v > best[0]):
                best = (v, j)
        if best is not None:
            used.add(best[1])
            ious.append(best[0])
            conf_diffs.append(abs(float(det["confidence"]) - float(on_sorted[best[1]]["confidence"])))
    return {
        "pytorch": len(pt_dets),
        "onnx": len(onnx_dets),
        "matched": len(ious),
        "pytorch_only": len(pt_dets) - len(ious),
        "onnx_only": len(onnx_dets) - len(ious),
        "matched_mean_iou": round(sum(ious) / len(ious), 4) if ious else None,
        "matched_min_iou": round(min(ious), 4) if ious else None,
        "max_abs_conf_diff": round(max(conf_diffs), 4) if conf_diffs else None,
    }


def timed_predict(model, img, *, weights_name: str, imgsz: int, conf: float, iou: float) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    dets, _ = predict_boxes_with_model(
        model, img, weights_name=weights_name, imgsz=imgsz, conf=conf, iou=iou,
    )
    return dets, (time.perf_counter() - t0) * 1000.0


def main() -> int:
    ap = argparse.ArgumentParser(description="轨道 A PyTorch vs ONNX 对照验证")
    ap.add_argument("--weights", default=DEFAULT_PT)
    ap.add_argument("--onnx", default=DEFAULT_ONNX)
    ap.add_argument("--manifest", default="demo/batch_manifest.json")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--latency-runs", type=int, default=5)
    ap.add_argument("--out", default="docs/corridor_onnx_verify.json")
    args = ap.parse_args()

    weights = Path(args.weights)
    onnx_path = Path(args.onnx)
    if not weights.is_file():
        raise SystemExit(f"PyTorch 权重不存在: {weights}")
    if not onnx_path.is_file():
        raise SystemExit(f"ONNX 权重不存在: {onnx_path}")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    base_dir = Path(args.manifest).resolve().parent
    pt_model = load_model(str(weights))
    onnx_model = load_model(str(onnx_path))

    images_out: list[dict] = []
    pt_lat: list[float] = []
    on_lat: list[float] = []
    for item in manifest["items"]:
        image_path = base_dir / item["image"]
        if not image_path.is_file():
            raise SystemExit(f"样例图不存在: {image_path}")
        img = cv2.imread(str(image_path))
        if img is None:
            raise SystemExit(f"无法读取样例图: {image_path}")
        h, w = img.shape[:2]
        # 先各预热 1 次，避免把首次分配/初始化算进延迟
        predict_boxes_with_model(pt_model, img, weights_name=weights.name, imgsz=args.imgsz, conf=args.conf, iou=args.iou)
        predict_boxes_with_model(onnx_model, img, weights_name=onnx_path.name, imgsz=args.imgsz, conf=args.conf, iou=args.iou)
        pt_times: list[float] = []
        on_times: list[float] = []
        pt_dets = on_dets = []
        for _ in range(max(1, args.latency_runs)):
            pt_dets, ms_pt = timed_predict(pt_model, img, weights_name=weights.name, imgsz=args.imgsz, conf=args.conf, iou=args.iou)
            on_dets, ms_on = timed_predict(onnx_model, img, weights_name=onnx_path.name, imgsz=args.imgsz, conf=args.conf, iou=args.iou)
            pt_times.append(ms_pt)
            on_times.append(ms_on)
        pt_lat.extend(pt_times)
        on_lat.extend(on_times)

        polygon = item["corridor"]
        gsd = item.get("gsd_cm_per_px")
        buffer_m = item.get("buffer_m")
        pt_events = evaluate_detections(
            pt_dets, polygon, w, h, buffer_ratio=0.12, buffer_m=buffer_m,
            gsd_cm_per_px=gsd, min_conf=args.conf,
        )
        on_events = evaluate_detections(
            on_dets, polygon, w, h, buffer_ratio=0.12, buffer_m=buffer_m,
            gsd_cm_per_px=gsd, min_conf=args.conf,
        )
        cmp = compare_detections(pt_dets, on_dets, iou_thr=args.match_iou)
        images_out.append({
            "image": item["image"],
            "id": item.get("id", ""),
            "detections": cmp,
            "events": {
                "pytorch": {
                    "total": len(pt_events),
                    **{k: v for k, v in summarize_events(pt_events).items() if k != "top_events"},
                },
                "onnx": {
                    "total": len(on_events),
                    **{k: v for k, v in summarize_events(on_events).items() if k != "top_events"},
                },
            },
            "latency_ms": {
                "pytorch_median": round(statistics.median(pt_times), 1),
                "onnx_median": round(statistics.median(on_times), 1),
                "runs": len(pt_times),
            },
        })

    def _lat_block(values: list[float]) -> dict:
        return {
            "samples": len(values),
            "median_ms": round(statistics.median(values), 1),
            "min_ms": round(min(values), 1),
            "max_ms": round(max(values), 1),
        }

    report = {
        "project": "powerline-uav-inspection",
        "report_type": "corridor_onnx_verify",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights": weights.name,
        "onnx": onnx_path.name,
        "onnx_size_mb": round(onnx_path.stat().st_size / 1024 / 1024, 2),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "match_iou_threshold": args.match_iou,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "note": "主机 CPU，同一进程内交替运行 PyTorch 与 ONNX Runtime；延迟含预处理/后处理，不含 HTTP/Base64/编码。",
        },
        "images": images_out,
        "totals": {
            "images": len(images_out),
            "pytorch_detections": sum(x["detections"]["pytorch"] for x in images_out),
            "onnx_detections": sum(x["detections"]["onnx"] for x in images_out),
            "matched": sum(x["detections"]["matched"] for x in images_out),
            "pytorch_only": sum(x["detections"]["pytorch_only"] for x in images_out),
            "onnx_only": sum(x["detections"]["onnx_only"] for x in images_out),
            "pytorch_events": sum(x["events"]["pytorch"]["total"] for x in images_out),
            "onnx_events": sum(x["events"]["onnx"]["total"] for x in images_out),
        },
        "latency_ms": {
            "pytorch": _lat_block(pt_lat),
            "onnx": _lat_block(on_lat),
            "runs_per_image": max(1, args.latency_runs),
        },
        "scope_note": (
            "仅对照 3 张 VisDrone 演示图上的框匹配与走廊规则汇总，不是完整 VisDrone 验证集 mAP，"
            "也不能证明 ONNX 与 PyTorch 数值等价；ONNX 只用于提供无 PyTorch 依赖的部署路径。"
            "GSD/buffer 为 manifest 中的演示假设值，不是现场标定；主机 CPU 延迟不是边缘设备实测。"
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"totals": report["totals"], "latency_ms": report["latency_ms"]}, ensure_ascii=False, indent=2))
    for row in images_out:
        print(row["image"], row["detections"], "events", row["events"]["pytorch"]["total"], "->", row["events"]["onnx"]["total"])
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())