"""绝缘子缺陷批处理汇总：排序、CSV、JSON 与单文件 HTML 看板。"""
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
    """缺陷风险高的排前面：max_level → 缺陷数 → 最高缺陷置信度。"""
    def key(item: dict[str, Any]):
        s = item["summary"]
        return (
            -LEVEL_RANK.get(s.get("max_level", "none"), 0),
            -int(s.get("defect_count", 0)),
            -float(s.get("max_defect_confidence") or 0.0),
            -int(s.get("critical_count", 0)),
        )
    return sorted(items, key=key)


def build_insulator_batch_report(
    name: str,
    items: list[dict[str, Any]],
    generated_at: str,
) -> dict[str, Any]:
    ordered = sort_items(items)
    totals = {
        "images": len(ordered),
        "with_defect": 0,
        "with_critical": 0,
        "defects": 0,
        "critical": 0,
        "warn": 0,
        "insulators": 0,
    }
    for item in ordered:
        s = item["summary"]
        if int(s.get("defect_count", 0)) > 0:
            totals["with_defect"] += 1
        if s.get("max_level") == "critical":
            totals["with_critical"] += 1
        totals["defects"] += int(s.get("defect_count", 0))
        totals["critical"] += int(s.get("critical_count", 0))
        totals["warn"] += int(s.get("warn_count", 0))
        totals["insulators"] += int(s.get("insulator_count", 0))
    return {
        "project": "powerline-uav-inspection",
        "report_type": "insulator_batch",
        "name": name,
        "generated_at": generated_at,
        "totals": totals,
        "quality_warning_images": sum(
            1 for item in ordered
            if (item.get("quality") or {}).get("status") == "warn"
        ),
        "items": ordered,
        "human_review_required": True,
        "scope_note": (
            "本批处理在 CPLID 公开数据集微调权重上运行；CPLID 缺陷图像包含"
            "合成/扩增样本，模型输出仅为缺陷候选，不能代表现场泛化精度，"
            "所有结果均需人工复核。"
        ),
    }


def write_csv(path: str | Path, report: dict[str, Any]) -> None:
    fields = [
        "item_id", "image", "defect_count", "critical", "warn",
        "insulator_count", "max_level", "max_defect_confidence",
        "annotated_image", "report_json",
    ]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in report["items"]:
            s = item["summary"]
            writer.writerow({
                "item_id": item.get("id", ""),
                "image": item.get("image", ""),
                "defect_count": s.get("defect_count", 0),
                "critical": s.get("critical_count", 0),
                "warn": s.get("warn_count", 0),
                "insulator_count": s.get("insulator_count", 0),
                "max_level": s.get("max_level", "none"),
                "max_defect_confidence": s.get("max_defect_confidence") or "",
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
    t = report["totals"]
    title = f"绝缘子缺陷巡检批处理 · {report.get('name', 'demo')}"
    rows: list[str] = []
    for item in report["items"]:
        s = item["summary"]
        max_conf = s.get("max_defect_confidence")
        top_html = (
            f'<span class="top-score">{float(max_conf):.2f}</span>'
            if max_conf is not None else '<span class="muted">无缺陷候选</span>'
        )
        rows.append(
            "<tr>"
            f'<td class="thumb-cell"><img class="thumb" loading="lazy" '
            f'src="{html.escape(item["annotated_rel"])}" alt="{html.escape(item["id"])} 标注图"></td>'
            f'<td><span class="mono">{html.escape(item["id"])}</span><br>'
            f'<span class="muted">{html.escape(item.get("image", ""))}</span>{_quality_badge(item)}</td>'
            f'<td>{_badge(s.get("max_level", "none"))}</td>'
            f'<td><span class="num n-crit">{s.get("critical_count", 0)}</span>'
            f'<span class="sep">/</span><span class="num n-warn">{s.get("warn_count", 0)}</span>'
            f'<span class="sep">·</span><span class="num n-info">{s.get("insulator_count", 0)}</span></td>'
            f'<td>{top_html}</td>'
            f'<td><a class="link" href="{html.escape(item["report_rel"])}">JSON</a></td>'
            "</tr>"
        )
    rows_html = "\n".join(rows)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg:#081218; --panel:#0f2028; --line:#203b45; --text:#e9f4f6;
    --muted:#86a3aa; --crit:#ff5b5b; --warn:#ffa13d; --info:#58c4ff; --ok:#30d18b;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:28px 20px 48px; }}
  header {{ border-bottom:1px solid var(--line); padding-bottom:18px; margin-bottom:22px; }}
  .kicker {{ color:var(--info); font-size:12px; letter-spacing:.16em; text-transform:uppercase; }}
  h1 {{ margin:8px 0 6px; font-size:26px; letter-spacing:.02em; }}
  .sub {{ color:var(--muted); font-size:13px; line-height:1.6; margin:0; }}
  .cards {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:20px 0 18px; }}
  .card {{ background:linear-gradient(160deg,var(--panel),#0b1a21); border:1px solid var(--line);
    border-radius:12px; padding:14px 16px; }}
  .card .label {{ color:var(--muted); font-size:12px; }}
  .card .value {{ display:block; font-size:28px; font-weight:700; margin-top:4px; }}
  .card .hint {{ color:var(--muted); font-size:11px; margin-top:2px; }}
  .warnbox {{ border:1px solid #5a4520; background:#201a0e; color:#f3d9ad;
    border-radius:10px; padding:12px 14px; font-size:12px; line-height:1.65; margin-bottom:18px; }}
  .table-wrap {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; overflow:auto; }}
  table {{ width:100%; border-collapse:collapse; min-width:820px; }}
  th {{ text-align:left; font-size:11px; letter-spacing:.08em; color:var(--muted);
    font-weight:600; padding:12px 12px; border-bottom:1px solid var(--line); }}
  td {{ padding:12px; border-bottom:1px solid #17323b; vertical-align:middle; font-size:13px; }}
  tr:last-child td {{ border-bottom:none; }}
  tr:hover td {{ background:#132b34; }}
  .thumb-cell {{ width:180px; }}
  .thumb {{ width:164px; height:92px; object-fit:cover; border-radius:8px;
    border:1px solid var(--line); display:block; background:#071015; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; color:#cfe8ee; }}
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
  .sep {{ color:#48656e; margin:0 3px; }}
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
    <div class="kicker">CPLID Insulator Defect Inspection · Batch Report</div>
    <h1>{html.escape(title)}</h1>
    <p class="sub">生成时间：{html.escape(report["generated_at"])} · YOLO11n @ 640 · conf 0.35 / critical 0.50 · 所有结果需人工复核</p>
  </header>

  <div class="cards">
    <div class="card"><span class="label">巡检图像</span><span class="value">{t["images"]}</span><span class="hint">权重只加载一次 · 质量提示 {report.get("quality_warning_images", 0)} 张</span></div>
    <div class="card"><span class="label">含缺陷候选图像</span><span class="value" style="color:var(--crit)">{t["with_defect"]}</span><span class="hint">其中严重 {t["with_critical"]} 张</span></div>
    <div class="card"><span class="label">严重 / 关注缺陷</span><span class="value" style="color:var(--crit)">{t["critical"]} / {t["warn"]}</span><span class="hint">按置信度分级</span></div>
    <div class="card"><span class="label">绝缘子串</span><span class="value" style="color:var(--info)">{t["insulators"]}</span><span class="hint">正常候选，仅作定位</span></div>
  </div>

  <div class="warnbox">{html.escape(report["scope_note"])}</div>

  <div class="table-wrap">
    <table>
      <thead><tr>
        <th>标注图</th><th>图像 / ID</th><th>最高等级</th>
        <th>严重 / 关注 · 绝缘子</th><th>最高缺陷置信度</th><th>原始报告</th>
      </tr></thead>
      <tbody>
{rows_html}
      </tbody>
    </table>
  </div>
  <footer>图例：红框 defect（严重 ≥0.50 / 关注 0.35–0.49）· 绿框 insulator。CPLID 验证集只有 170 张且缺陷含合成图像，本页仅用于演示与复核分流。质量提示来自分辨率/清晰度/曝光规则，仅提示人工优先查看，不拦截流程。</footer>
</div>
</body>
</html>
"""


def write_insulator_batch_outputs(out_dir: str | Path, report: dict[str, Any]) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "insulator_batch_report.json"
    csv_path = out / "insulator_batch_summary.csv"
    html_path = out / "index.html"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(csv_path, report)
    html_path.write_text(render_dashboard_html(report), encoding="utf-8")
    return {
        "batch_report_json": str(report_path),
        "batch_summary_csv": str(csv_path),
        "dashboard_html": str(html_path),
    }
