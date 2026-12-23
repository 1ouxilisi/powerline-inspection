#!/usr/bin/env python3
"""把 CPLID（VOC XML）转换为 YOLO 检测数据集；按 normal/defect 分层切分。

CPLID 来源：https://github.com/InsulatorData/InsulatorDataSet
  Normal_Insulators: 600 张，仅 insulator
  Defective_Insulators: 248 张，insulator + defect（labels 分别存放在
  labels/insulator 与 labels/defect 下）
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

CLASS_MAP = {"insulator": 0, "defect": 1}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _boxes_from_xml(xml_path: Path) -> tuple[list[tuple[int, float, float, float, float]], tuple[int, int]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = int(float(size.findtext("width")))
    height = int(float(size.findtext("height")))
    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name not in CLASS_MAP:
            continue
        b = obj.find("bndbox")
        x1 = max(0.0, min(float(b.findtext("xmin")), float(width)))
        y1 = max(0.0, min(float(b.findtext("ymin")), float(height)))
        x2 = max(0.0, min(float(b.findtext("xmax")), float(width)))
        y2 = max(0.0, min(float(b.findtext("ymax")), float(height)))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cx = (x1 + x2) / 2.0 / width
        cy = (y1 + y2) / 2.0 / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        boxes.append((CLASS_MAP[name], cx, cy, bw, bh))
    return boxes, (width, height)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def collect(root: Path) -> tuple[list[dict], list[dict]]:
    normal_dir = root / "Normal_Insulators"
    defect_dir = root / "Defective_Insulators"
    normal_items: list[dict] = []
    defect_items: list[dict] = []

    for img_path in sorted((normal_dir / "images").iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        xml = normal_dir / "labels" / f"{img_path.stem}.xml"
        if not xml.exists():
            raise FileNotFoundError(f"缺少标注: {xml}")
        boxes, size = _boxes_from_xml(xml)
        normal_items.append({"image": img_path, "boxes": boxes, "size": size,
                             "group": "normal", "id": f"N_{img_path.stem}"})

    for img_path in sorted((defect_dir / "images").iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        boxes: list[tuple[int, float, float, float, float]] = []
        size = None
        for sub in ("insulator", "defect"):
            xml = defect_dir / "labels" / sub / f"{img_path.stem}.xml"
            if not xml.exists():
                raise FileNotFoundError(f"缺少标注: {xml}")
            b, s = _boxes_from_xml(xml)
            boxes.extend(b)
            size = size or s
        defect_items.append({"image": img_path, "boxes": boxes, "size": size,
                             "group": "defect", "id": f"D_{img_path.stem}"})
    return normal_items, defect_items


def main() -> int:
    ap = argparse.ArgumentParser(description="CPLID VOC → YOLO 转换与分层切分")
    ap.add_argument("--cplid-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.cplid_root).resolve()
    out = Path(args.out_dir).resolve()
    normal_items, defect_items = collect(root)
    rng = random.Random(args.seed)
    rng.shuffle(normal_items)
    rng.shuffle(defect_items)

    def split(items: list[dict]) -> tuple[list[dict], list[dict]]:
        n_val = max(1, round(len(items) * args.val_ratio))
        return items[n_val:], items[:n_val]

    n_train, n_val = split(normal_items)
    d_train, d_val = split(defect_items)

    train_items = n_train + d_train
    val_items = n_val + d_val
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    stats = {
        "source": str(root),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "splits": {},
        "class_names": {str(v): k for k, v in CLASS_MAP.items()},
    }
    for split_name, items in (("train", train_items), ("val", val_items)):
        box_counts: Counter[str] = Counter()
        for item in items:
            dst_img = out / "images" / split_name / item["image"].name
            _link_or_copy(item["image"], dst_img)
            lines = []
            for cls, cx, cy, bw, bh in item["boxes"]:
                box_counts[stats["class_names"][str(cls)]] += 1
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            label_path = out / "labels" / split_name / f"{item['image'].stem}.txt"
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats["splits"][split_name] = {
            "images": len(items),
            "normal_images": sum(1 for i in items if i["group"] == "normal"),
            "defect_images": sum(1 for i in items if i["group"] == "defect"),
            "boxes": dict(box_counts),
        }

    data_yaml = (
        f"path: {out}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: insulator\n"
        "  1: defect\n"
    )
    (out / "data.yaml").write_text(data_yaml, encoding="utf-8")
    (out / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())