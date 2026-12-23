#!/usr/bin/env python3
"""从 docs/corridor_val_eval.json 生成静态评估报告页（自包含内联 CSS，无外链）。"""
from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path
from typing import Any


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def _model_names(report: dict[str, Any]) -> list[str]:
    return [m["name"] for m in report.get("models", [])]


def _short(name: str) -> str:
    if "onnx" in name.lower():
        return "ONNX"
    if name.lower().endswith(".pt"):
        return "PyTorch"
    return name


def _primary_slice(report: dict[str, Any]) -> str:
    for m in report.get("models", []):
        if "clean_holdout" in m.get("eval_slices", {}):
            return "clean_holdout"
    return "all_images"


def render_page(report: dict[str, Any]) -> str:
    models = report.get("models", [])
    names = _model_names(report)
    primary = _primary_slice(report)
    ds = report.get("dataset", {})
    counts = ds.get("split_counts", {})
    cfg = report.get("config", {})
    proto = report.get("corridor_protocol", {})
    esc = html.escape

    # 主指标行：按模型取 primary slice
    def metric_row(label: str, getter, digits: int = 3) -> str:
        cells = "".join(f"<td>{esc(_fmt(getter(m.get('eval_slices', {}).get(primary, {})), digits))}</td>" for m in models)
        return f"<tr><th>{esc(label)}</th>{cells}</tr>"

    primary_head = "".join(f"<th>{esc(_short(n))}<br><span class='muted'>{esc(n)}</span></th>" for n in names)
    primary_rows = [
        metric_row("评估图像", lambda s: s.get("images"), 0),
        metric_row("GT 目标框", lambda s: s.get("gt_instances"), 0),
        metric_row("mAP@0.5", lambda s: s.get("detection", {}).get("mAP50"), 4),
        metric_row("mAP@0.5:0.95", lambda s: s.get("detection", {}).get("mAP50_95"), 4),
        metric_row("工作点 Precision（conf 0.25 / IoU 0.5）", lambda s: s.get("operating_point", {}).get("precision"), 3),
        metric_row("工作点 Recall", lambda s: s.get("operating_point", {}).get("recall"), 3),
        metric_row("工作点 F1", lambda s: s.get("operating_point", {}).get("f1"), 3),
        metric_row("走廊事件 Precision", lambda s: s.get("corridor_events", {}).get("precision"), 3),
        metric_row("走廊事件 Recall", lambda s: s.get("corridor_events", {}).get("recall"), 3),
        metric_row("走廊事件 F1", lambda s: s.get("corridor_events", {}).get("f1"), 3),
        metric_row("事件 TP / FP / FN", lambda s: f"{s.get('corridor_events', {}).get('tp', 0)} / {s.get('corridor_events', {}).get('fp', 0)} / {s.get('corridor_events', {}).get('fn', 0)}", 0),
        metric_row("有 GT 事件的图像数 / 命中图像数", lambda s: f"{s.get('corridor_events', {}).get('image_level', {}).get('images_with_gt_events', 0)} / {s.get('corridor_events', {}).get('image_level', {}).get('images_with_gt_events_hit', 0)}", 0),
        metric_row("无 GT 事件图像 / 其中被报事件", lambda s: f"{s.get('corridor_events', {}).get('image_level', {}).get('images_without_gt_events', 0)} / {s.get('corridor_events', {}).get('image_level', {}).get('clean_images_flagged', 0)}", 0),
    ]

    # 切片对照
    slice_order = [("all_images", "全部 548 张（含训练重叠，仅对照）"),
                   ("train_seen", "train_seen · 旧训练子集（300）"),
                   ("legacy_val", "legacy_val · 旧验证集（100）"),
                   ("unseen_excluding_train", "unseen_excluding_train · 未见训练（248）"),
                   ("clean_holdout", "clean_holdout · 干净留出（148，主口径）")]
    slice_rows = []
    for key, label in slice_order:
        if not any(key in m.get("eval_slices", {}) for m in models):
            continue
        cells = ""
        for m in models:
            s = m.get("eval_slices", {}).get(key, {})
            cells += (f"<td>{s.get('images', 0)}</td><td>{_fmt(s.get('detection', {}).get('mAP50'), 4)}</td>"
                      f"<td>{_fmt(s.get('detection', {}).get('mAP50_95'), 4)}</td>"
                      f"<td>{_fmt(s.get('corridor_events', {}).get('precision'), 3)} / {_fmt(s.get('corridor_events', {}).get('recall'), 3)} / {_fmt(s.get('corridor_events', {}).get('f1'), 3)}</td>")
        cls = ' class="hl"' if key == primary else ""
        slice_rows.append(f"<tr{cls}><th>{esc(label)}</th>{cells}</tr>")

    # 每类 AP50 与事件计数（主切片）
    classes: list[str] = []
    if models:
        classes = list(models[0].get("eval_slices", {}).get(primary, {}).get("detection", {}).get("per_class", {}).keys())
    class_rows = []
    for c in classes:
        cells = ""
        gt_det = 0
        for m in models:
            s = m.get("eval_slices", {}).get(primary, {})
            pc = s.get("detection", {}).get("per_class", {}).get(c, {})
            gt_det = max(gt_det, int(pc.get("gt", 0)))
            ev = s.get("corridor_events", {}).get("per_class", {}).get(c, {})
            cells += (f"<td>{_fmt(pc.get('ap50'), 3)}</td><td>{_fmt(pc.get('ap50_95'), 3)}</td>"
                      f"<td>{ev.get('gt', 0)} / {ev.get('pred', 0)} / {ev.get('tp', 0)}</td>")
        class_rows.append(f"<tr><th>{esc(c)}</th><td>{gt_det}</td>{cells}</tr>")

    # 对比
    comp_html = ""
    for key, comp in report.get("comparison", {}).items():
        if primary not in comp:
            continue
        c = comp[primary]
        labels = [("mAP50", "mAP@0.5"), ("mAP50_95", "mAP@0.5:0.95"),
                  ("event_precision", "走廊事件 Precision"), ("event_recall", "走廊事件 Recall"),
                  ("event_f1", "走廊事件 F1")]
        rows = "".join(
            f"<tr><th>{esc(lbl)}</th><td>{_fmt(c[k]['base'], 4)}</td><td>{_fmt(c[k]['other'], 4)}</td>"
            f"<td>{c[k]['delta']:+.4f}</td></tr>"
            for k, lbl in labels if k in c
        )
        comp_html += (f"<p class='muted'>{esc(comp.get('base', ''))} → {esc(comp.get('other', ''))}（主切片 {esc(primary)}）</p>"
                      f"<div class='table-wrap'><table><thead><tr><th>指标</th><th>基准</th><th>对比</th><th>差值</th></tr></thead>"
                      f"<tbody>{rows}</tbody></table></div>")

    split_cards = "".join(
        f"<div class='card'><div class='k'>{esc(label)}</div><div class='v'>{esc(str(counts.get(key, 0)))}</div><div class='muted'>{esc(note)}</div></div>"
        for key, label, note in [
            ("all_images", "全部评估图像", "完整 VisDrone val 548"),
            ("train_seen", "train_seen", "旧训练用过的 300 张（泄漏风险）"),
            ("legacy_val", "legacy_val", "旧 100 张验证集（参与模型选择）"),
            ("clean_holdout", "clean_holdout", "既未训练也未用于旧验证的干净留出"),
        ]
    )

    limitations = "".join(f"<li>{esc(x)}</li>" for x in report.get("limitations", []))
    proto_poly = proto.get("polygon", [])
    poly_text = json.dumps(proto_poly, ensure_ascii=False)
    models_perf = "；".join(
        f"{_short(n)}：加载 {_fmt(m.get('model_load_s'), 2)}s，推理 {_fmt(m.get('inference_seconds'), 2)}s（{_fmt(m.get('seconds_per_image'), 3)} s/张）"
        for n, m in zip(names, models)
    )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>走廊代理评估 · powerline-inspection</title>
<style>
  :root {{ --bg:#0b1017; --panel:#111924; --line:#1e2b3a; --text:#e6edf5; --muted:#8fa1b7;
    --ok:#30d18b; --warn:#ffa13d; --crit:#ff6b6b; --info:#58c4ff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; line-height:1.6; }}
  .wrap {{ max-width:1240px; margin:0 auto; padding:30px 22px 46px; }}
  .eyebrow {{ color:var(--warn); letter-spacing:.14em; text-transform:uppercase; font-size:11px; font-weight:700; }}
  h1 {{ font-size:27px; margin:6px 0 4px; }}
  h2 {{ font-size:16px; margin:24px 0 10px; }}
  .sub {{ color:var(--muted); font-size:12px; }}
  .banner {{ background:rgba(255,161,61,.10); border:1px solid rgba(255,161,61,.35); color:#ffd8a8;
    padding:10px 13px; border-radius:10px; font-size:12px; margin:14px 0 16px; }}
  .cards {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px 14px; }}
  .card .k {{ color:var(--muted); font-size:11px; }}
  .card .v {{ font-size:25px; font-weight:800; margin:2px 0; }}
  .muted {{ color:var(--muted); font-size:11px; }}
  .table-wrap {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; overflow:auto; }}
  table {{ width:100%; border-collapse:collapse; min-width:720px; font-size:12px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
  thead th {{ color:#b7c7dc; font-size:11px; background:rgba(255,255,255,.02); }}
  tbody th {{ color:#c9d7e7; font-weight:600; }}
  tr.hl td, tr.hl th {{ background:rgba(48,209,139,.07); }}
  .num {{ font-variant-numeric:tabular-nums; }}
  .controls {{ display:flex; gap:14px; flex-wrap:wrap; margin-top:12px; font-size:12px; }}
  .controls a {{ color:var(--info); text-decoration:none; }}
  ul.lim {{ margin:0; padding-left:18px; color:#c2d0e0; font-size:12px; }}
  ul.lim li {{ margin:4px 0; }}
  footer {{ color:var(--muted); font-size:11px; margin-top:22px; line-height:1.7; }}
  @media (max-width:760px) {{ .cards {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="eyebrow">Powerline Inspection · Track A Evaluation</div>
  <h1>轨道 A 走廊代理评估 · VisDrone val</h1>
  <div class="sub">数据集：{esc(str(ds.get("name", "")))} · 评估 {ds.get("images_evaluated", 0)} / {ds.get("images_in_dir", 0)} 张 · GT {ds.get("gt_instances", 0)} 框 · 生成 {esc(str(report.get("generated_at", "")))}</div>

  <div class="banner"><b>先看口径：</b>VisDrone 是公开航拍交通目标检测数据集，不是电力巡检数据集；这里的“走廊事件”是把交通目标框送入同一套走廊规则（固定合成居中竖向带 + GSD 5.0 cm/px、buffer 8.0 m 假设）得到的代理指标，不代表真实线路、真实缺陷或现场泛化。所有结果仍要求人工复核。</div>

  <div class="cards">{split_cards}</div>

  <h2>泄漏审计：为什么只把 clean_holdout 当主指标</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>切片</th><th>图像数</th><th>规则</th></tr></thead>
    <tbody>
      <tr><th>train_seen</th><td>{counts.get("train_seen", 0)}</td><td>文件名出现在旧训练目录 <code>ds/images/train</code>（300 张）——旧训练曾用它们，直接从“验证集”里泄漏出去。</td></tr>
      <tr><th>legacy_val</th><td>{counts.get("legacy_val", 0)}</td><td>文件名出现在旧验证目录 <code>ds/images/val</code>（100 张），用于旧指标与模型选择，也不是干净留出。</td></tr>
      <tr class="hl"><th>clean_holdout</th><td>{counts.get("clean_holdout", 0)}</td><td><b>既不在旧训练也不在旧验证</b>；本报告将它作为主要泛化口径。</td></tr>
    </tbody>
  </table></div>

  <h2>主口径（{esc(primary)}）：{esc(" / ".join(names))}</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>指标</th>{primary_head}</tr></thead>
    <tbody>{''.join(primary_rows)}</tbody>
  </table></div>
  <p class="muted">注：合成走廊 + 160 px 缓冲区几乎覆盖每张图中央带，clean_holdout 全部 {counts.get("clean_holdout", 0)} 张都有至少 1 个 GT 事件（无 GT 事件图像 0 张），因此“图像级命中 148/148”不具区分度；请以检测 mAP 与事件级 P/R/F1 为准。</p>

  <h2>泄漏对照：同一批权重在不同切片上的差距</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>切片</th>{"".join(f"<th>{esc(_short(n))} 图像</th><th>mAP@0.5</th><th>mAP@0.5:0.95</th><th>事件 P / R / F1</th>" for n in names)}</tr></thead>
    <tbody>{''.join(slice_rows)}</tbody>
  </table></div>

  <h2>模型对比（{esc(primary)}）</h2>
  {comp_html or '<p class="muted">仅评估了一个模型。</p>'}

  <h2>每类明细（{esc(primary)}）</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>类别</th><th>GT 框数</th>{"".join(f"<th>{esc(_short(n))} AP50</th><th>AP50-95</th><th>事件 GT / 预测 / TP</th>" for n in names)}</tr></thead>
    <tbody>{''.join(class_rows)}</tbody>
  </table></div>
  <p class="muted">car 仍是主支撑类；bicycle、awning-tricycle、tricycle、van 等小目标/稀有类 AP 明显偏低，与“航拍小目标 + 类别不均衡”一致，不做拔高。</p>

  <h2>协议与复现</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>项</th><th>值</th></tr></thead>
    <tbody>
      <tr><th>评估图像选择</th><td>{esc(str(ds.get("selection", "")))}；stride={ds.get("stride", 1)}、offset={ds.get("offset", 0)}；图像名 SHA256 <code>{esc(str(ds.get("image_names_sha256", ""))[:16])}…</code></td></tr>
      <tr><th>低阈值 / NMS</th><td>conf {cfg.get("conf_low", 0.001)}、NMS IoU {cfg.get("nms_iou", 0.7)}、max_det {cfg.get("max_det", 300)}、imgsz {cfg.get("imgsz", 960)}</td></tr>
      <tr><th>工作点 / 事件匹配</th><td>conf {cfg.get("operating_conf", 0.25)}、工作点 IoU {cfg.get("operating_iou", 0.5)}、事件匹配 IoU {cfg.get("event_match_iou", 0.5)}</td></tr>
      <tr><th>AP 实现</th><td>{esc(str(cfg.get("ap_interpolation", "")))}；逐 IoU 阈值 {esc(str(cfg.get("map_iou_thresholds", [])))}</td></tr>
      <tr><th>合成走廊多边形（归一化）</th><td><code>{esc(poly_text)}</code> · {esc(str(proto.get("polygon_note", "")))}</td></tr>
      <tr><th>几何与规则</th><td>GSD {proto.get("gsd_cm_per_px", "—")} cm/px（假设）、buffer {proto.get("buffer_m", "—")} m、min_proximity {proto.get("min_proximity", "—")}、critical ≥ {proto.get("critical_score", "—")}、warn ≥ {proto.get("warn_score", "—")}</td></tr>
      <tr><th>GT 事件定义</th><td>{esc(str(proto.get("gt_event_definition", "")))}</td></tr>
      <tr><th>本次推理耗时（4 vCPU 主机 CPU，单进程）</th><td>{esc(models_perf)}</td></tr>
      <tr><th>复现命令</th><td><code>python3 evaluate_corridor.py --images-dir &lt;VisDrone_dataset&gt;/images/val --labels-dir &lt;VisDrone_dataset&gt;/labels/val --train-images-dir &lt;uav2&gt;/ds/images/train --legacy-val-images-dir &lt;uav2&gt;/ds/images/val --weights &lt;pt&gt; &lt;onnx&gt; --out docs/corridor_val_eval.json</code>；随后 <code>python3 build_corridor_eval_report.py</code></td></tr>
    </tbody>
  </table></div>

  <h2>局限与不声称</h2>
  <ul class="lim">{limitations}</ul>

  <div class="controls">
    <a href="../index.html">← 返回统一复核单</a>
    <a href="../robustness/index.html">轨道 B 绝缘子鲁棒性测试 →</a>
    <a href="corridor_val_eval.json" download>下载评估 JSON</a>
    <a href="https://github.com/1ouxilisi/powerline-inspection">GitHub 仓库 ↗</a>
  </div>
  <footer>本页由 <code>build_corridor_eval_report.py</code> 从 <code>docs/corridor_val_eval.json</code> 生成；所有指标可在本地重跑，数据文件不入库。页面无外部脚本/字体/图片。</footer>
</div>
</body>
</html>
"""


def write_report(report_path: str | Path, out_dir: str | Path) -> dict[str, str]:
    report_path = Path(report_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    html_path = out / "index.html"
    html_path.write_text(render_page(report), encoding="utf-8")
    json_out = out / "corridor_val_eval.json"
    shutil.copyfile(report_path, json_out)
    return {"html": str(html_path), "json": str(json_out)}


def main() -> None:
    p = argparse.ArgumentParser(description="生成走廊代理评估静态报告页")
    p.add_argument("--report", default="docs/corridor_val_eval.json")
    p.add_argument("--out-dir", default="demo/sortie_report/eval")
    args = p.parse_args()
    paths = write_report(args.report, args.out_dir)
    print(json.dumps(paths, ensure_ascii=False))


if __name__ == "__main__":
    main()
