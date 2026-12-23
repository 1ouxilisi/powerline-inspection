#!/usr/bin/env python3
"""多帧巡检入口：逐帧推理后按类别与位置关联成 track，输出去重后的时间线看板。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from powerline_inspect.inference import load_model, run_inspection
from powerline_inspect.sequence import (
    associate_frames,
    build_sequence_report,
    write_sequence_outputs,
)


def _safe_stem(text: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._") or "frame"
    return stem[:80]


def main() -> int:
    ap = argparse.ArgumentParser(description="电力线路走廊外部隐患 · 多帧时序聚合")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", default="demo/sequence")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--buffer-ratio", type=float, default=0.12)
    ap.add_argument("--iou-threshold", type=float, default=0.25)
    ap.add_argument("--center-gap", type=float, default=0.08)
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames_cfg = data.get("frames")
    if not isinstance(frames_cfg, list) or not frames_cfg:
        raise ValueError("manifest 需要非空 frames 数组")
    base = manifest_path.parent
    out_dir = Path(args.out_dir)
    frames_out = out_dir / "frames"
    frames_out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.weights)
    weights_name = Path(args.weights).name
    frames: list[dict] = []

    for idx, item in enumerate(frames_cfg, start=1):
        if "image" not in item or "corridor" not in item:
            raise ValueError(f"frames[{idx - 1}] 需要 image 与 corridor")
        image_path = Path(item["image"])
        if not image_path.is_absolute():
            image_path = (base / image_path).resolve()
        stem = f"f{idx:02d}_{_safe_stem(str(item.get('id', f'frame_{idx:02d}')))}"
        report = run_inspection(
            str(image_path), args.weights, item["corridor"], str(frames_out),
            imgsz=args.imgsz, buffer_ratio=args.buffer_ratio,
            buffer_m=float(item.get("buffer_m", 10.0)),
            gsd_cm_per_px=(float(item["gsd_cm_per_px"]) if item.get("gsd_cm_per_px") is not None else None),
            model=model, weights_name=weights_name, artifact_stem=stem,
            image_label=str(item["image"]),
            context={k: item[k] for k in ("line_id", "tower_span", "source", "note") if k in item},
        )
        ann_rel = Path(report["artifacts"]["annotated_image"]).relative_to(out_dir).as_posix()
        rep_rel = Path(report["artifacts"]["report_json"]).relative_to(out_dir).as_posix()
        frames.append({
            "id": str(item.get("id", f"frame_{idx:02d}")),
            "image": str(item["image"]),
            "timestamp_s": float(item.get("timestamp_s", idx - 1)),
            "image_size": report["image_size"],
            "summary": report["summary"],
            "event_count": report["summary"]["total"],
            "events": report["events"],
            "annotated_rel": ann_rel,
            "report_rel": rep_rel,
        })
        s = report["summary"]
        print(f"[{idx}/{len(frames_cfg)}] {item.get('id', idx)}: total={s['total']} {s['counts']} max={s['max_level']}")

    tracks = associate_frames(
        frames, iou_threshold=args.iou_threshold, max_center_gap=args.center_gap,
    )
    sequence = build_sequence_report(
        str(data.get("name", manifest_path.stem)), frames, tracks,
        datetime.now().isoformat(timespec="seconds"),
    )
    artifacts = write_sequence_outputs(out_dir, sequence)
    print(json.dumps({"totals": sequence["totals"], "artifacts": artifacts},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
