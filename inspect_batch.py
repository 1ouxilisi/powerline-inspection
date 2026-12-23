#!/usr/bin/env python3
"""批量巡检入口：一次加载权重，输出逐图标注/JSON + CSV + 批处理看板。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from powerline_inspect.batch import build_batch_report, write_batch_outputs
from powerline_inspect.inference import load_model, run_inspection
from powerline_inspect.rules import load_corridor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _safe_stem(text: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._") or "item"
    return stem[:80]


def _validate_polygon(polygon) -> list[list[float]]:
    if not isinstance(polygon, list) or len(polygon) < 3:
        raise ValueError("corridor polygon 至少需要 3 个点")
    out = []
    for p in polygon:
        if not (isinstance(p, (list, tuple)) and len(p) == 2):
            raise ValueError("polygon 点必须为 [x, y]")
        x, y = float(p[0]), float(p[1])
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("polygon 坐标必须在 0..1 内")
        out.append([x, y])
    return out


def _load_manifest(path: Path) -> tuple[str, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("manifest 需要非空 items 数组")
    base = path.parent
    out: list[dict] = []
    for i, item in enumerate(items):
        if "image" not in item or "corridor" not in item:
            raise ValueError(f"items[{i}] 需要 image 与 corridor")
        image_path = Path(item["image"])
        if not image_path.is_absolute():
            image_path = (base / image_path).resolve()
        ctx = {
            k: item[k] for k in ("line_id", "tower_span", "source", "note") if k in item
        }
        out.append({
            "id": str(item.get("id", f"item_{i + 1:02d}")),
            "image_path": str(image_path),
            "image_label": str(item["image"]),
            "corridor": _validate_polygon(item["corridor"]),
            "gsd_cm_per_px": item.get("gsd_cm_per_px"),
            "buffer_m": item.get("buffer_m"),
            "context": ctx,
        })
    return str(data.get("name", path.stem)), out


def _load_dir(images_dir: Path, corridor_file: str, limit: int | None) -> tuple[str, list[dict]]:
    cfg = load_corridor(corridor_file)
    corridor = cfg["polygon"]
    files = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise ValueError(f"目录中没有图像: {images_dir}")
    if limit:
        files = files[:limit]
    return images_dir.name, [
        {
            "id": p.stem,
            "image_path": str(p.resolve()),
            "image_label": str(p),
            "corridor": corridor,
            "gsd_cm_per_px": cfg.get("gsd_cm_per_px"),
            "buffer_m": cfg.get("buffer_m"),
            "context": {"source": images_dir.name},
        }
        for p in files
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="电力线路走廊外部隐患 · 批量巡检")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="批处理 manifest JSON")
    src.add_argument("--images-dir", help="图像目录（同一走廊多边形）")
    ap.add_argument("--corridor", default="corridor.example.json",
                    help="与 --images-dir 搭配的走廊配置")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", default="demo/batch")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--buffer-ratio", type=float, default=0.12)
    ap.add_argument("--gsd-cm-per-px", type=float, default=None,
                    help="可选：默认 GSD cm/px；manifest 条目可单独覆盖")
    ap.add_argument("--buffer-m", type=float, default=None,
                    help="GSD 模式默认缓冲区（米），默认 10")
    args = ap.parse_args()

    if args.manifest:
        manifest_name, queue = _load_manifest(Path(args.manifest))
    else:
        manifest_name, queue = _load_dir(Path(args.images_dir), args.corridor, args.limit)

    out_dir = Path(args.out_dir)
    items_dir = out_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.weights)
    weights_name = Path(args.weights).name
    items = []
    used_stems: set[str] = set()

    for idx, item in enumerate(queue, start=1):
        if not Path(item["image_path"]).exists():
            raise FileNotFoundError(f"图像不存在: {item['image_path']}")
        stem = _safe_stem(item["id"])
        if stem in used_stems:
            stem = f"{stem}_{idx:02d}"
        used_stems.add(stem)
        gsd = item.get("gsd_cm_per_px")
        if gsd is None:
            gsd = args.gsd_cm_per_px
        buffer_m = item.get("buffer_m")
        if buffer_m is None:
            buffer_m = args.buffer_m if args.buffer_m is not None else 10.0
        if gsd is not None and float(gsd) <= 0:
            raise ValueError(f"{item['id']} 的 gsd_cm_per_px 必须为正数")
        if float(buffer_m) <= 0:
            raise ValueError(f"{item['id']} 的 buffer_m 必须为正数")
        report = run_inspection(
            item["image_path"], args.weights, item["corridor"], str(items_dir),
            imgsz=args.imgsz, buffer_ratio=args.buffer_ratio,
            buffer_m=float(buffer_m), gsd_cm_per_px=(
                float(gsd) if gsd is not None else None
            ),
            model=model, weights_name=weights_name, artifact_stem=stem,
            image_label=item["image_label"], context=item["context"],
        )
        ann_rel = Path(report["artifacts"]["annotated_image"]).relative_to(out_dir).as_posix()
        rep_rel = Path(report["artifacts"]["report_json"]).relative_to(out_dir).as_posix()
        items.append({
            "id": item["id"],
            "image": item["image_label"],
            "context": item["context"],
            "image_size": report["image_size"],
            "corridor": report["corridor"],
            "summary": report["summary"],
            "quality": report["image_quality"],
            "annotated_rel": ann_rel,
            "report_rel": rep_rel,
        })
        s = report["summary"]
        print(f"[{idx}/{len(queue)}] {item['id']}: total={s['total']} "
              f"{s['counts']} max={s['max_level']}")

    batch = build_batch_report(
        manifest_name, items, datetime.now().isoformat(timespec="seconds")
    )
    artifacts = write_batch_outputs(out_dir, batch)
    print(json.dumps({"totals": batch["totals"], "artifacts": artifacts},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())