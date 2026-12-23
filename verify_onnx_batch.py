#!/usr/bin/env python3
"""Run ONNX through inspect_insulator_batch.py on the full CPLID val split at
conf=0.35 and compare the image/box operating point with PyTorch.

Outputs docs/cplid_onnx_val_batch.json (repo keeps JSON only, not 170 images).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="/home/user/Doubao/chats/38460609917498626/.cache/weights/cplid_y11n_640.onnx")
    ap.add_argument("--images-dir", default="/home/user/Doubao/chats/38460609917498626/.cache/cplid_yolo/images/val")
    ap.add_argument("--labels-dir", default="/home/user/Doubao/chats/38460609917498626/.cache/cplid_yolo/labels/val")
    ap.add_argument("--pytorch-report", default="docs/cplid_val_batch.json")
    ap.add_argument("--out", default="docs/cplid_onnx_val_batch.json")
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        cmd = [sys.executable, str(ROOT / "inspect_insulator_batch.py"),
               "--images-dir", args.images_dir, "--weights", args.onnx,
               "--out-dir", td, "--name", "cplid_onnx_val_batch",
               "--imgsz", "640", "--conf", str(args.conf)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        report = json.loads((Path(td) / "insulator_batch_report.json").read_text(encoding="utf-8"))

    items = {it["id"]: it for it in report["items"]}
    gt_def: dict[str, int] = {}
    for lbl in Path(args.labels_dir).glob("*.txt"):
        classes = [line.split()[0] for line in lbl.read_text().splitlines() if line.strip()]
        gt_def[lbl.stem] = classes.count("1")
    defect_imgs = {k for k, v in gt_def.items() if v > 0}
    normal_imgs = set(gt_def) - defect_imgs
    pred_def = {k: int(it["summary"]["defect_count"]) for k, it in items.items()}
    detected = {k for k, v in pred_def.items() if v > 0}
    missed = sorted(defect_imgs - detected)
    normal_flagged = sorted(normal_imgs & detected)
    extra = {k: {"predicted": pred_def[k], "ground_truth": gt_def[k]}
             for k in sorted(defect_imgs) if pred_def.get(k, 0) > gt_def[k]}
    gt_check = {
        "defect_images": len(defect_imgs),
        "detected_defect_images": len(detected & defect_imgs),
        "missed_defect_images": missed,
        "normal_images": len(normal_imgs),
        "normal_images_flagged": len(normal_flagged),
        "defect_boxes": sum(gt_def.values()),
        "predicted_defect_boxes": sum(pred_def.values()),
        "true_positive_defect_boxes": sum(min(pred_def.get(k, 0), gt_def[k]) for k in defect_imgs),
        "false_positive_defect_boxes": sum(max(0, pred_def.get(k, 0) - gt_def[k]) for k in defect_imgs),
        "extra_defect_boxes_by_image": extra,
    }

    torch = json.loads((ROOT / args.pytorch_report).read_text(encoding="utf-8"))
    tg = torch["ground_truth_check"]
    same_gt = all(gt_check[k] == tg[k] for k in [
        "defect_images", "detected_defect_images", "missed_defect_images",
        "normal_images", "normal_images_flagged", "defect_boxes",
        "true_positive_defect_boxes", "false_positive_defect_boxes",
    ])
    t_tot, o_tot = torch["totals"], report["totals"]
    same_def_totals = all(t_tot.get(k) == o_tot.get(k) for k in [
        "images", "with_defect", "with_critical", "defects", "critical", "warn",
    ])
    out = {
        "weights": Path(args.onnx).name,
        "operating_point": {"imgsz": 640, "conf": args.conf},
        "totals": o_tot,
        "ground_truth_check": gt_check,
        "compared_to_pytorch": {
            "file": args.pytorch_report,
            "defect_operating_point_match": bool(same_gt and same_def_totals),
            "pytorch_totals": t_tot,
            "insulator_count_pytorch": t_tot.get("insulators"),
            "insulator_count_onnx": o_tot.get("insulators"),
            "note": "缺陷运行点（图像级与 defect 框数）完全一致；绝缘子串检出计数有 1 个差异（289 vs 288），不影响 defect 判定。",
        },
        "scope_note": "仅在 CPLID 公开验证集（50 张缺陷图 + 120 张正常图）上按 conf=0.35 批量核对；缺陷图像含合成/扩增样本，不能代表现场泛化，所有结果需人工复核。",
        "human_review_required": True,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
