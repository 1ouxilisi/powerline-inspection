#!/usr/bin/env python3
"""Build the known-failure gallery from a full CPLID validation batch output.

Takes ONNX batch annotated images + reports (e.g. /tmp/cplid_onnx_batch/items)
and overlays the GT defect box in cyan so misses / extra boxes are inspectable.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
CASES = {
    "036": {"kind": "missed_defect", "title": "漏检", "label": "GT defect (missed)"},
    "055": {"kind": "missed_defect", "title": "漏检", "label": "GT defect (missed)"},
    "018": {"kind": "extra_defect_box", "title": "多框", "label": "GT defect (1 GT vs 2 model boxes)"},
}


def parse_gt(label_path: Path, size: tuple[int, int]) -> list[dict]:
    w, h = size
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, bw, bh = parts
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        x1 = round((cx - bw / 2) * w, 1)
        y1 = round((cy - bh / 2) * h, 1)
        x2 = round((cx + bw / 2) * w, 1)
        y2 = round((cy + bh / 2) * h, 1)
        boxes.append({"class_id": int(cls), "class_name": "defect" if cls == "1" else "insulator",
                      "cx": round(cx, 4), "cy": round(cy, 4), "w": round(bw, 4), "h": round(bh, 4),
                      "bbox_px": [x1, y1, x2, y2]})
    return boxes


def draw_gt(annotated: Path, gt_defects: list[dict], label: str, out_path: Path) -> None:
    im = Image.open(annotated).convert("RGB")
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT_PATH, 22)
    for b in gt_defects:
        x1, y1, x2, y2 = b["bbox_px"]
        draw.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline=(8, 12, 18), width=7)
        draw.rectangle([x1, y1, x2, y2], outline=(51, 225, 255), width=4)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = y1 - th - 12 if y1 - th - 12 > 0 else y2 + 6
        tx = min(max(0, x1), im.width - tw - 12)
        draw.rectangle([tx - 4, ty - 3, tx + tw + 6, ty + th + 5], fill=(8, 12, 18))
        draw.text((tx, ty), label, fill=(51, 225, 255), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, quality=90)


def render_html(report: dict) -> str:
    cards = []
    for it in report["items"]:
        badge_cls = "miss" if it["kind"] == "missed_defect" else "extra"
        cards.append(f'''
    <article class="case">
      <div class="case-head">
        <span class="case-id">#{it["id"]}</span>
        <span class="badge {badge_cls}">{it["title"]}</span>
        <span class="muted">{it["image"]} · {it["image_size"][0]}×{it["image_size"][1]}</span>
      </div>
      <a class="img-wrap" href="{it["image_rel"]}" target="_blank" rel="noopener">
        <img src="{it["image_rel"]}" alt="{it["id"]} 失败样例：{it["title"]}" loading="lazy">
      </a>
      <div class="metrics">
        <div><b>{it["gt_defect_boxes"]}</b><span>GT defect 框</span></div>
        <div><b>{it["predicted_defect_boxes"]}</b><span>模型 defect 框</span></div>
        <div><b>{it["max_defect_confidence"] if it["max_defect_confidence"] is not None else "—"}</b><span>最高 defect 置信度</span></div>
      </div>
      <p>{it["note"]}</p>
      <div class="links"><a href="{it["report_rel"]}">单图 JSON ↗</a></div>
    </article>''')
    cards_html = "\n".join(cards)
    return f'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>电力巡检 · 已知失败样例</title>
<style>
  :root{{--bg:#0d1117;--panel:#161b22;--line:#2a3340;--text:#e6edf3;--muted:#8b949e;
    --crit:#ff6b6b;--warn:#ffa13d;--info:#33e1ff;--ok:#30d18b;}}
  *{{box-sizing:border-box}}
  body{{margin:0;background:var(--bg);color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;}}
  .wrap{{max-width:1180px;margin:0 auto;padding:30px 22px 54px}}
  .kicker{{color:var(--info);font-size:12px;letter-spacing:.16em;text-transform:uppercase}}
  h1{{margin:8px 0 6px;font-size:27px}}
  .sub{{color:var(--muted);font-size:13px;line-height:1.65;margin:0}}
  .top-links{{margin:14px 0 0;display:flex;gap:14px;flex-wrap:wrap;font-size:12px}}
  a{{color:var(--info);text-decoration:none}}
  .summary{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:18px 0 14px}}
  .card{{background:linear-gradient(160deg,var(--panel),#10151c);border:1px solid var(--line);
    border-radius:12px;padding:13px 16px}}
  .card b{{display:block;font-size:24px;margin-bottom:2px}}
  .card span{{color:var(--muted);font-size:12px}}
  .warnbox{{border:1px solid #5a4520;background:#201a0e;color:#f3d9ad;border-radius:10px;
    padding:11px 14px;font-size:12px;line-height:1.65;margin-bottom:18px}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}}
  .case{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px}}
  .case-head{{display:flex;align-items:center;gap:8px;margin-bottom:10px;flex-wrap:wrap}}
  .case-id{{font-family:ui-monospace,Menlo,monospace;font-weight:700;font-size:16px}}
  .badge{{font-size:11px;font-weight:700;border-radius:999px;padding:3px 9px}}
  .badge.miss{{color:#9adfff;background:rgba(88,196,255,.12);border:1px solid rgba(88,196,255,.4)}}
  .badge.extra{{color:#ffb1b1;background:rgba(255,107,107,.12);border:1px solid rgba(255,107,107,.45)}}
  .muted{{color:var(--muted);font-size:11px}}
  .img-wrap{{display:block;border:1px solid var(--line);border-radius:9px;overflow:hidden;background:#080c11}}
  .img-wrap img{{display:block;width:100%;height:auto}}
  .metrics{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:11px 0 9px}}
  .metrics div{{background:#10151c;border:1px solid #1f2833;border-radius:8px;padding:8px 10px}}
  .metrics b{{display:block;font-size:17px;color:var(--warn)}}
  .metrics span{{color:var(--muted);font-size:10px}}
  .case p{{font-size:12px;line-height:1.65;color:#c9d4e0;margin:0 0 8px}}
  .links{{font-size:12px}}
  footer{{color:var(--muted);font-size:11px;line-height:1.7;margin-top:20px;border-top:1px solid var(--line);padding-top:14px}}
  @media (max-width:760px){{.summary{{grid-template-columns:1fr}}h1{{font-size:22px}}}}
</style>
</head>
<body>
<div class="wrap">
  <div class="kicker">Powerline Inspection · Known Failure Cases</div>
  <h1>已知失败样例 · CPLID 验证集</h1>
  <p class="sub">不是只挑成功案例。这里直接展示完整 170 张验证集批量核对里剩下的 3 个已知问题：2 张漏检 + 1 张多框。模型为 ONNX 权重（640 输入、conf=0.35），结果与 PyTorch 缺陷运行点一致。</p>
  <div class="top-links">
    <a href="../sortie_report/index.html">← 返回统一复核单</a>
    <a href="failure_cases.json">failure_cases.json ↗</a>
    <a href="https://github.com/1ouxilisi/powerline-inspection">GitHub 仓库 ↗</a>
  </div>

  <div class="summary">
    <div class="card"><b>48 / 50</b><span>缺陷图检出（漏检 036、055）</span></div>
    <div class="card"><b>0 / 120</b><span>正常图被误标</span></div>
    <div class="card"><b>49 = 48 TP + 1 FP</b><span>defect 框（018 多 1 个框）</span></div>
  </div>

  <div class="warnbox"><b>如何看图：</b>青色框是 CPLID 真值 defect 框（GT），为说明失败原因叠加在模型输出标注图上；红色是模型输出的 defect 候选，绿色是 insulator 串。公开 CPLID 验证集只有 170 张且缺陷部分含合成/扩增图像，这 3 个样例只说明当前模型在这批数据上的错误模式，不代表现场泛化，也不构成生产验收结论。</div>

  <div class="grid">
{cards_html}
  </div>

  <footer>失败模式：小目标缺陷在 640 分辨率下漏检（036、055）；同一缺陷附近产生 2 个候选框（018：0.86 critical + 0.39 warn）。可能的下一步是用更高分辨率切片、难例重采样或按杆塔/相机做跨域复核，但在拿到现场数据前不先堆模型。所有条目均需人工复核。</footer>
</div>
</body>
</html>
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotated-dir", required=True, help="完整验证集 ONNX 批量输出的 items 目录")
    ap.add_argument("--labels-dir", required=True, help="YOLO 验证集 labels/val 目录")
    ap.add_argument("--out-dir", default="demo/failure_cases")
    args = ap.parse_args()

    src = Path(args.annotated_dir)
    labels = Path(args.labels_dir)
    out = Path(args.out_dir)
    items_dir = out / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((src.parent / "insulator_batch_report.json").read_text(encoding="utf-8"))
    by_id = {it["id"]: it for it in summary["items"]}

    report_items = []
    for cid, meta in CASES.items():
        annotated = src / f"{cid}_annotated.jpg"
        report_src = src / f"{cid}_report.json"
        if not annotated.exists() or not report_src.exists():
            raise FileNotFoundError(f"missing batch output for {cid} in {src}")
        report = json.loads(report_src.read_text(encoding="utf-8"))
        size = tuple(report["image_size"])
        gt = parse_gt(labels / f"{cid}.txt", size)
        gt_defects = [b for b in gt if b["class_id"] == 1]
        img_rel = f"items/{cid}_annotated_gt.jpg"
        draw_gt(annotated, gt_defects, meta["label"], out / img_rel)
        shutil.copyfile(report_src, items_dir / f"{cid}_report.json")
        s = report["summary"]
        if meta["kind"] == "missed_defect":
            note = (f"真值有 {len(gt_defects)} 个 defect 框，模型输出 0 个 defect（仅检出 1 条 insulator 串，"
                    f"置信度 {report['insulator_events'][0]['confidence']:.2f}）。")
        else:
            confs = " / ".join(f"{e['confidence']:.2f} {e['level']}" for e in report["defect_events"])
            note = (f"真值只有 1 个 defect 框，模型在同一位置附近输出 2 个候选框（{confs}）；"
                    "其中一个是高置信重复框，在全验证集统计里记为 1 个 FP。")
        report_items.append({
            "id": cid,
            "image": report["image"],
            "image_size": list(size),
            "kind": meta["kind"],
            "title": meta["title"],
            "gt_defect_boxes": len(gt_defects),
            "predicted_defect_boxes": s["defect_count"],
            "max_defect_confidence": s["max_defect_confidence"],
            "insulator_count": s["insulator_count"],
            "gt_boxes": gt_defects,
            "image_rel": img_rel,
            "report_rel": f"items/{cid}_report.json",
            "note": note,
        })

    report = {
        "project": "powerline-uav-inspection",
        "report_type": "failure_gallery",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": {"weights": "cplid_y11n_640.onnx", "imgsz": 640, "conf": 0.35},
        "dataset": "CPLID validation split (170 images: 50 defect + 120 normal)",
        "summary": {
            "cases": 3,
            "missed_defect_images": ["036", "055"],
            "extra_box_images": ["018"],
            "detected_defect_images": 48,
            "defect_images": 50,
            "normal_images_flagged": 0,
            "normal_images": 120,
            "defect_boxes": "49 = 48 TP + 1 FP",
        },
        "scope_note": "CPLID 公开验证集中的已知失败样例，仅用于说明错误模式；缺陷数据含合成/扩增图像，不代表现场泛化，需人工复核。",
        "human_review_required": True,
        "items": report_items,
    }
    (out / "failure_cases.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "index.html").write_text(render_html(report), encoding="utf-8")
    print(json.dumps({"cases": [it["id"] for it in report_items], "out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
