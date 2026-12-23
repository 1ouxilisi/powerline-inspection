"""批处理汇总：CSV、JSON 与单文件 HTML 看板（引用同目录相对图片）。"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

from .quality import quality_label

LEVEL_RANK = {"none": 0, "info": 1, "warn": 2, "critical": 3}
LEVEL_LABEL = {"critical": "严重", "warn": "关注", "info": "提示", "none": "无"}


def sort_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """风险高的排前面：max_level → critical 数 → 最高分。"""
    def key(item: dict[str, Any]):
        s = item["summary"]
        top = s["top_events"][0]["risk_score"] if s.get("top_events") else 0.0
        return (
            -LEVEL_RANK.get(s.get("max_level", "none"), 0),
            -int(s.get("counts", {}).get("critical", 0)),
            -float(top),
        )
    return sorted(items, key=key)


def build_batch_report(manifest_name: str, items: list[dict[str, Any]],
                       generated_at: str) -> dict[str, Any]:
    ordered = sort_items(items)
    totals = {"images": len(ordered), "events": 0,
              "critical": 0, "warn": 0, "info": 0}
    images_with_critical = 0
    for item in ordered:
        s = item["summary"]
        c = s.get("counts", {})
        totals["events"] += int(s.get("total", 0))
        totals["critical"] += int(c.get("critical", 0))
        totals["warn"] += int(c.get("warn", 0))
        totals["info"] += int(c.get("info", 0))
        if int(c.get("critical", 0)) > 0:
            images_with_critical += 1
    modes = sorted({
        str(i.get("corridor", {}).get("mode"))
        for i in ordered if i.get("corridor", {}).get("mode")
    })
    return {
        "project": "powerline-uav-inspection",
        "report_type": "batch",
        "manifest": manifest_name,
        "generated_at": generated_at,
        "totals": totals,
        "images_with_critical": images_with_critical,
        "quality_warning_images": sum(
            1 for item in ordered
            if (item.get("quality") or {}).get("status") == "warn"
        ),
        "corridor_modes": modes,
        "items": ordered,
        "human_review_required": True,
        "scope_note": (
            "批处理演示沿用了 VisDrone 交通目标检测模型，仅验证“多图巡检 → "
            "走廊外部隐患分级 → 风险排序 → 人工复核”链路，不代表电力设备"
            "本体缺陷检测或生产验收结论。"
        ),
    }


def write_csv(path: str | Path, report: dict[str, Any]) -> None:
    fields = [
        "item_id", "line_id", "tower_span", "image", "total",
        "critical", "warn", "info", "max_level", "top_class",
        "top_score", "corridor_mode", "gsd_cm_per_px", "buffer_m",
        "annotated_image", "report_json",
    ]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in report["items"]:
            s = item["summary"]
            top = s["top_events"][0] if s.get("top_events") else {}
            writer.writerow({
                "item_id": item.get("id", ""),
                "line_id": item.get("context", {}).get("line_id", ""),
                "tower_span": item.get("context", {}).get("tower_span", ""),
                "image": item.get("image", ""),
                "total": s.get("total", 0),
                "critical": s.get("counts", {}).get("critical", 0),
                "warn": s.get("counts", {}).get("warn", 0),
                "info": s.get("counts", {}).get("info", 0),
                "max_level": s.get("max_level", "none"),
                "top_class": top.get("class_name", ""),
                "top_score": top.get("risk_score", ""),
                "corridor_mode": item.get("corridor", {}).get("mode", ""),
                "gsd_cm_per_px": item.get("corridor", {}).get("gsd_cm_per_px", ""),
                "buffer_m": item.get("corridor", {}).get("buffer_m", ""),
                "annotated_image": item.get("annotated_rel", ""),
                "report_json": item.get("report_rel", ""),
            })


def _badge(level: str) -> str:
    label = LEVEL_LABEL.get(level, level)
    return f'<span class="badge b-{html.escape(level)}">{html.escape(label)}</span>'


def _quality_badge(item: dict[str, Any]) -> str:
    codes = (item.get("quality") or {}).get("warning_codes") or []
    if not codes:
        return ""
    text = "质量：" + " / ".join(quality_label(c) for c in codes)
    return f'<br><span class="qbadge">{html.escape(text)}</span>'


def render_dashboard_html(report: dict[str, Any]) -> str:
    """生成深色巡检看板；图片用相对路径，需与 items/ 同目录打开。"""
    t = report["totals"]
    title = f"电力走廊巡检批处理 · {report.get('manifest', 'demo')}"
    rows: list[str] = []
    for item in report["items"]:
        s = item["summary"]
        c = s.get("counts", {})
        top = s["top_events"][0] if s.get("top_events") else None
        ctx = item.get("context", {})
        top_html = (
            f'<span class="top-cls">{html.escape(str(top["class_name"]))}</span>'
            f'<span class="top-score">{top["risk_score"]:.1f}</span>'
            if top else '<span class="muted">无命中</span>'
        )
        rows.append(
            '<tr>'
            f'<td class="thumb-cell"><img class="thumb" loading="lazy" '
            f'src="{html.escape(item["annotated_rel"])}" alt="{html.escape(item["id"])} 标注图"></td>'
            f'<td><span class="mono">{html.escape(item["id"])}</span><br>'
            f'<span class="muted">{html.escape(ctx.get("line_id", "—"))} / '
            f'{html.escape(ctx.get("tower_span", "—"))}</span>{_quality_badge(item)}</td>'
            f'<td>{_badge(s.get("max_level", "none"))}</td>'
            f'<td><span class="num n-crit">{c.get("critical", 0)}</span>'
            f'<span class="sep">/</span><span class="num n-warn">{c.get("warn", 0)}</span>'
            f'<span class="sep">/</span><span class="num n-info">{c.get("info", 0)}</span></td>'
            f'<td>{top_html}</td>'
            f'<td><a class="link" href="{html.escape(item["report_rel"])}">JSON</a></td>'
            '</tr>'
        )
    rows_html = "\n".join(rows)
    modes = report.get("corridor_modes") or []
    mode_text = (" · 走廊模式：" + " / ".join(str(m) for m in modes)) if modes else ""
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg:#0b1220; --panel:#111c2f; --line:#22324a; --text:#e8eef7;
    --muted:#8aa0bb; --crit:#ff5b5b; --warn:#ffa13d; --info:#58c4ff; --ok:#30d18b;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:28px 20px 48px; }}
  header {{ border-bottom:1px solid var(--line); padding-bottom:18px; margin-bottom:22px; }}
  .kicker {{ color:var(--warn); font-size:12px; letter-spacing:.16em; text-transform:uppercase; }}
  h1 {{ margin:8px 0 6px; font-size:26px; letter-spacing:.02em; }}
  .sub {{ color:var(--muted); font-size:13px; line-height:1.6; margin:0; }}
  .cards {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:20px 0 18px; }}
  .card {{ background:linear-gradient(160deg,var(--panel),#0e1829); border:1px solid var(--line);
    border-radius:12px; padding:14px 16px; }}
  .card .label {{ color:var(--muted); font-size:12px; }}
  .card .value {{ display:block; font-size:28px; font-weight:700; margin-top:4px; }}
  .card .hint {{ color:var(--muted); font-size:11px; margin-top:2px; }}
  .warnbox {{ border:1px solid #5a4520; background:#201a0e; color:#f3d9ad;
    border-radius:10px; padding:12px 14px; font-size:12px; line-height:1.65; margin-bottom:18px; }}
  .table-wrap {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; overflow:auto; }}
  table {{ width:100%; border-collapse:collapse; min-width:860px; }}
  th {{ text-align:left; font-size:11px; letter-spacing:.08em; color:var(--muted);
    font-weight:600; padding:12px 12px; border-bottom:1px solid var(--line); }}
  td {{ padding:12px; border-bottom:1px solid #1a2940; vertical-align:middle; font-size:13px; }}
  tr:last-child td {{ border-bottom:none; }}
  tr:hover td {{ background:#15233a; }}
  .thumb-cell {{ width:190px; }}
  .thumb {{ width:174px; height:98px; object-fit:cover; border-radius:8px;
    border:1px solid var(--line); display:block; background:#0a101b; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; color:#cfe0f6; }}
  .muted {{ color:var(--muted); font-size:11px; }}
  .badge {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:11px; font-weight:700; }}
  .qbadge {{ display:inline-block; margin-top:4px; padding:2px 7px; border-radius:6px; font-size:10px;
    color:#ffd28a; background:rgba(255,161,61,.12); border:1px solid rgba(255,161,61,.35); }}
  .b-critical {{ background:rgba(255,91,91,.16); color:var(--crit); border:1px solid rgba(255,91,91,.45); }}
  .b-warn {{ background:rgba(255,161,61,.16); color:var(--warn); border:1px solid rgba(255,161,61,.45); }}
  .b-info {{ background:rgba(88,196,255,.14); color:var(--info); border:1px solid rgba(88,196,255,.4); }}
  .b-none {{ background:rgba(48,209,139,.12); color:var(--ok); border:1px solid rgba(48,209,139,.35); }}
  .num {{ font-weight:700; font-size:15px; margin-right:3px; }}
  .n-crit {{ color:var(--crit); }} .n-warn {{ color:var(--warn); }} .n-info {{ color:var(--info); }}
  .sep {{ color:#485c77; margin:0 3px; }}
  .top-cls {{ color:#d7e8ff; margin-right:8px; }}
  .top-score {{ font-weight:800; color:var(--crit); }}
  .link {{ color:var(--info); text-decoration:none; font-size:12px; }}
  .link:hover {{ text-decoration:underline; }}
  footer {{ color:var(--muted); font-size:11px; line-height:1.7; margin-top:16px; }}
  @media (max-width:720px) {{ .cards {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} h1 {{ font-size:21px; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="kicker">Powerline Corridor Inspection · Batch Report</div>
    <h1>{html.escape(title)}</h1>
    <p class="sub">生成时间：{html.escape(report["generated_at"])} · 规则：class_weight × confidence × proximity{html.escape(mode_text)} · 所有结果需人工复核</p>
  </header>

  <div class="cards">
    <div class="card"><span class="label">巡检图片</span><span class="value">{t["images"]}</span><span class="hint">严重风险 {report["images_with_critical"]} 张 · 质量提示 {report.get("quality_warning_images", 0)} 张</span></div>
    <div class="card"><span class="label">命中事件</span><span class="value">{t["events"]}</span><span class="hint">已过滤走廊缓冲区外目标</span></div>
    <div class="card"><span class="label">严重 / 关注</span><span class="value" style="color:var(--crit)">{t["critical"]} / {t["warn"]}</span><span class="hint">优先复核严重事件</span></div>
    <div class="card"><span class="label">提示</span><span class="value" style="color:var(--info)">{t["info"]}</span><span class="hint">分数 &lt; 40</span></div>
  </div>

  <div class="warnbox">{html.escape(report["scope_note"])}</div>

  <div class="table-wrap">
    <table>
      <thead><tr>
        <th>标注图</th><th>区段 / 帧</th><th>最高等级</th>
        <th>严重 / 关注 / 提示</th><th>最高分事件</th><th>原始报告</th>
      </tr></thead>
      <tbody>
{rows_html}
      </tbody>
    </table>
  </div>
  <footer>图例：红框 critical（≥70）· 橙框 warn（40–69.9）· 蓝框 info（&lt;40）· 黄色多边形为演示走廊范围。风险分为归一化像素代理，不是地理米制距离。质量提示来自分辨率/清晰度/曝光规则，仅提示人工优先查看，不拦截流程。</footer>
</div>
</body>
</html>
"""


def write_batch_outputs(out_dir: str | Path, report: dict[str, Any]) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "batch_report.json"
    csv_path = out / "batch_summary.csv"
    html_path = out / "index.html"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(csv_path, report)
    html_path.write_text(render_dashboard_html(report), encoding="utf-8")
    return {
        "batch_report_json": str(report_path),
        "batch_summary_csv": str(csv_path),
        "dashboard_html": str(html_path),
    }