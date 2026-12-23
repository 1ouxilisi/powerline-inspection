#!/usr/bin/env python3
"""从 docs/cplid_robustness.json 生成轨道 B 鲁棒性压力测试静态页（自包含内联 CSS）。"""
from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path
from typing import Any


def _f(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.1f}%"


def _signed(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    v = float(value)
    return f"{v:+.{digits}f}"


def render_page(report: dict[str, Any]) -> str:
    esc = html.escape
    ds = report.get("dataset", {})
    cfg = report.get("config", {})
    model = report.get("model", {})
    timing = report.get("timing", {})
    summary = report.get("summary", {})
    conds = report.get("conditions", [])
    clean = next((c for c in conds if c.get("id") == "clean"), conds[0] if conds else {})
    worst_recall = summary.get("worst_defect_image_recall", {}) or {}
    worst_f1 = summary.get("worst_box_f1", {}) or {}
    worst_fa = summary.get("worst_normal_images_flagged", {}) or {}
    labels = {c.get("id"): c.get("label", c.get("id")) for c in conds}

    cards = "".join([
        f"<div class='card'><div class='k'>clean 缺陷图召回</div><div class='v'>{clean.get('defect_images_flagged', 0)}/{clean.get('defect_images', 0)}</div><div class='muted'>{_pct(clean.get('defect_image_recall'))} · 每张缺陷图至少 1 个 defect 候选</div></div>",
        f"<div class='card'><div class='k'>clean 正常图误报</div><div class='v'>{clean.get('normal_images_flagged', 0)}/{clean.get('normal_images', 0)}</div><div class='muted'>正常图出现任意 defect 候选即计误报</div></div>",
        f"<div class='card'><div class='k'>clean 缺陷框 F1</div><div class='v'>{_f(clean.get('box_f1'), 3)}</div><div class='muted'>P {_f(clean.get('box_precision'), 3)} / R {_f(clean.get('box_recall'), 3)} · IoU 0.5</div></div>",
        f"<div class='card'><div class='k'>最差召回 / 最差 F1</div><div class='v'>{esc(str(labels.get(worst_recall.get('id'), worst_recall.get('id', '—'))))} · {_pct(worst_recall.get('value'))}</div><div class='muted'>最差 F1：{esc(str(labels.get(worst_f1.get('id'), worst_f1.get('id', '—'))))} · {_f(worst_f1.get('value'), 3)}；最差误报：{esc(str(labels.get(worst_fa.get('id'), worst_fa.get('id', '—'))))} · {worst_fa.get('value', 0)} 张</div></div>",
    ])

    rows = []
    for c in conds:
        delta = c.get("delta_vs_clean", {})
        cls = ' class="hl"' if c.get("id") == "clean" else ""
        rows.append(
            f"<tr{cls}><th>{esc(str(c.get('label', c.get('id'))))}<br><span class='muted'><code>{esc(str(c.get('id')))}</code> · {esc(str(c.get('description', '')))}</span></th>"
            f"<td>{c.get('defect_images_flagged', 0)}/{c.get('defect_images', 0)}<br><span class='muted'>{_pct(c.get('defect_image_recall'))}</span></td>"
            f"<td>{c.get('normal_images_flagged', 0)}/{c.get('normal_images', 0)}<br><span class='muted'>{_pct(c.get('normal_image_false_alarm_rate'))}</span></td>"
            f"<td>{c.get('predicted_defect_boxes', 0)}<br><span class='muted'>critical {c.get('critical_defect_boxes', 0)}</span></td>"
            f"<td>{c.get('box_tp', 0)} / {c.get('box_fp', 0)} / {c.get('box_fn', 0)}</td>"
            f"<td>{_f(c.get('box_precision'), 3)} / {_f(c.get('box_recall'), 3)} / <b>{_f(c.get('box_f1'), 3)}</b></td>"
            f"<td>{_signed(delta.get('defect_image_recall'), 3) if delta else '基线'}<br><span class='muted'>{_signed(delta.get('box_f1'), 3) if delta else '—'}</span></td></tr>"
        )

    detail_rows = []
    for c in conds:
        missed = ", ".join(c.get("missed_defect_images", [])) or "无"
        fa_ids = ", ".join(c.get("normal_flagged_ids", [])) or "无"
        detail_rows.append(
            f"<tr><th>{esc(str(c.get('label', c.get('id'))))}</th><td>{esc(missed)}</td><td>{esc(fa_ids)}</td>"
            f"<td>{_f(c.get('mean_insulator_count'), 2)}</td></tr>"
        )

    conds_meta = "；".join(f"{c.get('id')}（{c.get('label')}）" for c in cfg.get("conditions", []))
    time_rows = "".join(
        f"<tr><th>{esc(str(labels.get(cid, cid)))} <span class='muted'><code>{esc(str(cid))}</code></span></th><td>{sec} s</td></tr>"
        for cid, sec in (timing.get("by_condition_seconds", {}) or {}).items()
    )
    limitations = "".join(f"<li>{esc(x)}</li>" for x in report.get("limitations", []))
    sha = str(model.get("sha256", ""))

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>绝缘子鲁棒性压力测试 · powerline-inspection</title>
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
  .card .v {{ font-size:23px; font-weight:800; margin:2px 0; }}
  .muted {{ color:var(--muted); font-size:11px; }}
  .table-wrap {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; overflow:auto; }}
  table {{ width:100%; border-collapse:collapse; min-width:760px; font-size:12px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
  thead th {{ color:#b7c7dc; font-size:11px; background:rgba(255,255,255,.02); }}
  tbody th {{ color:#c9d7e7; font-weight:600; }}
  tr.hl td, tr.hl th {{ background:rgba(48,209,139,.07); }}
  .controls {{ display:flex; gap:14px; flex-wrap:wrap; margin-top:12px; font-size:12px; }}
  .controls a {{ color:var(--info); text-decoration:none; }}
  ul.lim {{ margin:0; padding-left:18px; color:#c2d0e0; font-size:12px; }}
  ul.lim li {{ margin:4px 0; }}
  footer {{ color:var(--muted); font-size:11px; margin-top:22px; line-height:1.7; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:11px; color:#bfe9ff; }}
  @media (max-width:760px) {{ .cards {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="eyebrow">Powerline Inspection · Track B Robustness</div>
  <h1>轨道 B 绝缘子鲁棒性压力测试 · CPLID val</h1>
  <div class="sub">模型：{esc(str(model.get("weights", "")))}（{esc(str(model.get("runtime", "")))}） · 图像 {ds.get("images", 0)} 张（缺陷 {ds.get("defect_images", 0)} / 正常 {ds.get("normal_images", 0)}） · GT defect 框 {ds.get("gt_defect_boxes", 0)} · 生成 {esc(str(report.get("generated_at", "")))}</div>

  <div class="banner"><b>口径先说清：</b>这是在同一批 CPLID val 图像上施加可复现的<b>合成图像退化</b>，固定运行点 imgsz {cfg.get("imgsz", 640)} / conf {cfg.get("conf", 0.35)} / critical_conf {cfg.get("critical_conf", 0.5)} 观察敏感度。不是现场雨雾/跨相机数据，没有做扰动训练；CPLID 缺陷部分含合成/扩增样本，样本量小，所有结果仍需人工复核，不构成现场泛化或生产验收。</div>

  <div class="cards">{cards}</div>

  <h2>各扰动条件结果（同一 170 张图；Δ 列相对 clean）</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>条件</th><th>缺陷图召回</th><th>正常图误报</th><th>预测 defect 框</th><th>框 TP / FP / FN</th><th>框 P / R / F1</th><th>Δ 召回 / Δ F1</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table></div>
  <p class="muted">图像级召回 = 至少出现 1 个 defect 候选的缺陷图数 / 50；正常图误报 = 至少出现 1 个 defect 候选的正常图数 / 120；框级 P/R/F1 按 defect 类别做 IoU {cfg.get("box_match_iou", 0.5)} 贪心匹配（预测框先经过 conf 0.35 过滤与 NMS IoU {cfg.get("nms_iou", 0.7)}）。</p>

  <h2>漏检与误报明细</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>条件</th><th>漏检缺陷图 ID</th><th>误报正常图 ID</th><th>平均 insulator 串数</th></tr></thead>
    <tbody>{''.join(detail_rows)}</tbody>
  </table></div>

  <h2>协议、模型与复现</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>项</th><th>值</th></tr></thead>
    <tbody>
      <tr><th>运行点</th><td>imgsz {cfg.get("imgsz", 640)}、conf {cfg.get("conf", 0.35)}、critical_conf {cfg.get("critical_conf", 0.5)}、NMS IoU {cfg.get("nms_iou", 0.7)}、缺陷框匹配 IoU {cfg.get("box_match_iou", 0.5)}</td></tr>
      <tr><th>扰动条件（确定性 seed={cfg.get("seed", "—")}）</th><td>{esc(conds_meta)}</td></tr>
      <tr><th>权重</th><td>{esc(str(model.get("weights", "")))} · SHA256 <code>{esc(sha[:16])}…</code></td></tr>
      <tr><th>数据来源</th><td>{esc(str(ds.get("source", "")))}；{esc(str(ds.get("note", "")))}</td></tr>
      <tr><th>耗时（4 vCPU 主机 CPU，ONNX Runtime 单进程）</th><td>加载 {timing.get("load_seconds", "—")} s；推理合计 {timing.get("total_inference_seconds", "—")} s。{esc(str(timing.get("note", "")))}</td></tr>
      <tr><th>复现命令</th><td><code>python3 evaluate_insulator_robustness.py --onnx &lt;cplid_y11n_640.onnx&gt; --out docs/cplid_robustness.json</code>；随后 <code>python3 build_insulator_robustness_report.py</code></td></tr>
    </tbody>
  </table></div>

  <h2>逐条件耗时（仅记录，不作时延 SLA）</h2>
  <div class="table-wrap"><table><thead><tr><th>条件</th><th>墙钟耗时</th></tr></thead><tbody>{time_rows or '<tr><td colspan="2">—</td></tr>'}</tbody></table></div>

  <h2>局限与不声称</h2>
  <ul class="lim">{limitations}</ul>

  <div class="controls">
    <a href="../eval/index.html">← 返回轨道 A 走廊评估</a>
    <a href="../index.html">← 返回统一复核单</a>
    <a href="cplid_robustness.json" download>下载鲁棒性 JSON</a>
    <a href="https://github.com/1ouxilisi/powerline-inspection">GitHub 仓库 ↗</a>
  </div>
  <footer>本页由 <code>build_insulator_robustness_report.py</code> 从 <code>docs/cplid_robustness.json</code> 生成；页面无外部脚本/字体/图片。所有指标可在本地重跑，CPLID 图像不入库。</footer>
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
    json_out = out / "cplid_robustness.json"
    shutil.copyfile(report_path, json_out)
    return {"html": str(html_path), "json": str(json_out)}


def main() -> None:
    p = argparse.ArgumentParser(description="生成绝缘子鲁棒性压力测试静态报告页")
    p.add_argument("--report", default="docs/cplid_robustness.json")
    p.add_argument("--out-dir", default="demo/sortie_report/robustness")
    args = p.parse_args()
    print(json.dumps(write_report(args.report, args.out_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()
