"""单架次/单批次复核单：把两条轨道的批处理结果汇总成一个统一复核入口。"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

LEVEL_LABEL = {"critical": "严重", "warn": "关注", "info": "提示", "none": "无"}
TRACK_LABEL = {"corridor": "轨道 A · 走廊外部隐患", "insulator": "轨道 B · 绝缘子缺陷"}


def pick_review_queue(
    corridor: dict[str, Any],
    insulator: dict[str, Any],
    *,
    corridor_root: str = "../batch",
    insulator_root: str = "../insulator_batch",
    max_each: int = 4,
) -> list[dict[str, Any]]:
    """从两条轨道各取最多 max_each 个严重项，按分数/置信度统一排序。"""
    queue: list[dict[str, Any]] = []
    c_count = 0
    for item in corridor.get("items", []):
        s = item.get("summary", {})
        if s.get("max_level") != "critical" or c_count >= max_each:
            continue
        top = s["top_events"][0] if s.get("top_events") else {}
        cls = str(top.get("class_name", "目标"))
        score = float(top.get("risk_score", 0.0))
        queue.append({
            "track": "corridor",
            "id": item.get("id", ""),
            "image": item.get("image", ""),
            "level": "critical",
            "issue": f"{cls} 进入走廊或缓冲区",
            "score": round(score, 1),
            "metric_label": "风险分",
            "detail": (
                f"严重 {s.get('counts', {}).get('critical', 0)} · "
                f"关注 {s.get('counts', {}).get('warn', 0)} · "
                f"提示 {s.get('counts', {}).get('info', 0)}"
            ),
            "annotated_rel": f"{corridor_root.rstrip('/')}/{item.get('annotated_rel', '')}",
            "report_rel": f"{corridor_root.rstrip('/')}/{item.get('report_rel', '')}",
            "review_status": "pending",
        })
        c_count += 1

    i_count = 0
    for item in insulator.get("items", []):
        s = item.get("summary", {})
        if s.get("max_level") != "critical" or i_count >= max_each:
            continue
        conf = float(s.get("max_defect_confidence") or 0.0)
        queue.append({
            "track": "insulator",
            "id": item.get("id", ""),
            "image": item.get("image", ""),
            "level": "critical",
            "issue": "检测到绝缘子缺陷候选",
            "score": round(conf * 100.0, 1),
            "metric_label": "缺陷置信度",
            "detail": (
                f"缺陷候选 {s.get('defect_count', 0)} · "
                f"绝缘子串 {s.get('insulator_count', 0)}"
            ),
            "annotated_rel": f"{insulator_root.rstrip('/')}/{item.get('annotated_rel', '')}",
            "report_rel": f"{insulator_root.rstrip('/')}/{item.get('report_rel', '')}",
            "review_status": "pending",
        })
        i_count += 1

    queue.sort(key=lambda x: (-x["score"], x["track"], x["id"]))
    return queue


def build_sortie_report(
    corridor: dict[str, Any],
    insulator: dict[str, Any],
    *,
    name: str = "demo_sortie",
    generated_at: str = "",
    corridor_root: str = "../batch",
    insulator_root: str = "../insulator_batch",
    max_each: int = 4,
) -> dict[str, Any]:
    queue = pick_review_queue(
        corridor, insulator, corridor_root=corridor_root,
        insulator_root=insulator_root, max_each=max_each,
    )
    c_tot = corridor.get("totals", {})
    i_tot = insulator.get("totals", {})
    return {
        "project": "powerline-uav-inspection",
        "report_type": "sortie_review",
        "name": name,
        "generated_at": generated_at,
        "corridor": {
            "source_name": corridor.get("manifest", ""),
            "totals": c_tot,
            "images_with_critical": corridor.get("images_with_critical", 0),
            "corridor_modes": corridor.get("corridor_modes", []),
            "dashboard_rel": f"{corridor_root.rstrip('/')}/index.html",
            "report_rel": f"{corridor_root.rstrip('/')}/batch_report.json",
        },
        "insulator": {
            "source_name": insulator.get("name", ""),
            "totals": i_tot,
            "dashboard_rel": f"{insulator_root.rstrip('/')}/index.html",
            "report_rel": f"{insulator_root.rstrip('/')}/insulator_batch_report.json",
        },
        "review_queue": queue,
        "totals": {
            "queued": len(queue),
            "corridor_images": int(c_tot.get("images", 0)),
            "corridor_critical": int(c_tot.get("critical", 0)),
            "insulator_images": int(i_tot.get("images", 0)),
            "insulator_with_defect": int(i_tot.get("with_defect", 0)),
        },
        "human_review_required": True,
        "scope_note": (
            "本复核单将两个独立演示批次的输出汇总到同一页面，仅用于演示"
            "统一复核入口；轨道 A 是 VisDrone 交通目标走廊代理，轨道 B 是 "
            "CPLID 公开数据集微调结果，两者不是同一次真实巡检，指标不混用，"
            "所有条目均需人工复核。"
        ),
    }


def _badge(track: str) -> str:
    label = TRACK_LABEL.get(track, track)
    cls = "b-a" if track == "corridor" else "b-b"
    return f'<span class="track-badge {cls}">{html.escape(label)}</span>'


def render_sortie_html(report: dict[str, Any]) -> str:
    t = report["totals"]
    c = report["corridor"]
    i = report["insulator"]
    ct, it = c["totals"], i["totals"]
    rows: list[str] = []
    for idx, item in enumerate(report["review_queue"], start=1):
        rows.append(
            "<tr>"
            f'<td class="prio">P1</td>'
            f'<td class="thumb-cell"><img class="thumb" loading="lazy" '
            f'src="{html.escape(item["annotated_rel"])}" alt="{html.escape(item["id"])} 标注图"></td>'
            f'<td>{_badge(item["track"])}<br><span class="muted">{html.escape(item["detail"])}</span></td>'
            f'<td><span class="mono">{html.escape(item["id"])}</span><br>'
            f'<span class="muted">{html.escape(item["issue"])}</span></td>'
            f'<td><span class="score">{item["score"]:.1f}</span><br>'
            f'<span class="muted">{html.escape(item["metric_label"])}</span></td>'
            f'<td><span class="pending">待复核</span></td>'
            f'<td><a class="link" href="{html.escape(item["report_rel"])}">JSON</a></td>'
            "</tr>"
        )
    rows_html = "\n".join(rows) or '<tr><td colspan="7" class="muted">本次没有需要立即复核的严重条目。</td></tr>'
    title = f"电力巡检复核单 · {report.get('name', 'demo')}"
    mode_text = " / ".join(str(m) for m in c.get("corridor_modes") or []) or "—"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg:#0d1117; --panel:#161b22; --line:#2a3340; --text:#e6edf3;
    --muted:#8b949e; --crit:#ff6b6b; --warn:#ffa13d; --info:#58c4ff; --ok:#30d18b;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
  .wrap {{ max-width:1260px; margin:0 auto; padding:30px 22px 52px; }}
  header {{ border-bottom:1px solid var(--line); padding-bottom:18px; margin-bottom:20px; }}
  .kicker {{ color:var(--warn); font-size:12px; letter-spacing:.16em; text-transform:uppercase; }}
  h1 {{ margin:8px 0 6px; font-size:27px; letter-spacing:.01em; }}
  .sub {{ color:var(--muted); font-size:13px; line-height:1.6; margin:0; }}
  .cards {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:18px 0 16px; }}
  .card {{ background:linear-gradient(160deg,var(--panel),#10151c); border:1px solid var(--line);
    border-radius:12px; padding:14px 16px; }}
  .card .label {{ color:var(--muted); font-size:12px; }}
  .card .value {{ display:block; font-size:27px; font-weight:700; margin-top:4px; }}
  .card .hint {{ color:var(--muted); font-size:11px; margin-top:2px; }}
  .warnbox {{ border:1px solid #5a4520; background:#201a0e; color:#f3d9ad;
    border-radius:10px; padding:11px 14px; font-size:12px; line-height:1.65; margin-bottom:16px; }}
  .tracks {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:18px; }}
  .track {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }}
  .track h2 {{ font-size:15px; margin:0 0 6px; }}
  .track p {{ color:var(--muted); font-size:12px; line-height:1.6; margin:0 0 8px; }}
  .track .links a {{ color:var(--info); font-size:12px; text-decoration:none; margin-right:12px; }}
  .section-title {{ font-size:15px; margin:0 0 8px; }}
  .table-wrap {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; overflow:auto; }}
  table {{ width:100%; border-collapse:collapse; min-width:980px; }}
  th {{ text-align:left; font-size:11px; letter-spacing:.06em; color:var(--muted);
    font-weight:600; padding:11px 12px; border-bottom:1px solid var(--line); }}
  td {{ padding:11px 12px; border-bottom:1px solid #1d2530; vertical-align:middle; font-size:12px; }}
  tr:last-child td {{ border-bottom:none; }}
  tr:hover td {{ background:#1a222d; }}
  .prio {{ color:var(--crit); font-family:ui-monospace,Menlo,monospace; font-weight:700; }}
  .thumb-cell {{ width:170px; }}
  .thumb {{ width:154px; height:86px; object-fit:cover; border-radius:8px;
    border:1px solid var(--line); display:block; background:#080c11; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; color:#d6e4f0; }}
  .muted {{ color:var(--muted); font-size:11px; line-height:1.5; }}
  .track-badge {{ display:inline-block; padding:3px 8px; border-radius:999px; font-size:10px; font-weight:700; }}
  .b-a {{ color:#ffd08a; background:rgba(255,161,61,.13); border:1px solid rgba(255,161,61,.35); }}
  .b-b {{ color:#9adfff; background:rgba(88,196,255,.12); border:1px solid rgba(88,196,255,.35); }}
  .score {{ font-weight:800; font-size:16px; color:var(--crit); }}
  .pending {{ display:inline-block; padding:3px 8px; border-radius:999px; font-size:11px;
    color:var(--warn); background:rgba(255,161,61,.12); border:1px solid rgba(255,161,61,.4); }}
  .link {{ color:var(--info); text-decoration:none; font-size:12px; }}
  footer {{ color:var(--muted); font-size:11px; line-height:1.7; margin-top:16px; }}
  @media (max-width:760px) {{ .cards {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
    .tracks {{ grid-template-columns:1fr; }} h1 {{ font-size:21px; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="kicker">Powerline Inspection · Unified Review Queue</div>
    <h1>{html.escape(title)}</h1>
    <p class="sub">生成时间：{html.escape(report["generated_at"])} · 走廊模式：{html.escape(mode_text)} · 所有条目强制人工复核</p>
  </header>

  <div class="cards">
    <div class="card"><span class="label">走廊巡检图像</span><span class="value">{t["corridor_images"]}</span><span class="hint">轨道 A · 严重事件 {t["corridor_critical"]}</span></div>
    <div class="card"><span class="label">绝缘子巡检图像</span><span class="value" style="color:var(--info)">{t["insulator_images"]}</span><span class="hint">轨道 B · 含缺陷候选 {t["insulator_with_defect"]} 张</span></div>
    <div class="card"><span class="label">统一复核队列</span><span class="value" style="color:var(--crit)">{t["queued"]}</span><span class="hint">仅列两条轨道的严重条目</span></div>
    <div class="card"><span class="label">人工复核</span><span class="value" style="color:var(--warn)">必需</span><span class="hint">非生产验收结论</span></div>
  </div>

  <div class="warnbox">{html.escape(report["scope_note"])}</div>

  <div class="tracks">
    <div class="track">
      <h2>轨道 A · 走廊外部隐患</h2>
      <p>批次：{html.escape(str(c.get("source_name", "—")))} · 命中 {ct.get("events", 0)} 个事件（严重 {ct.get("critical", 0)} / 关注 {ct.get("warn", 0)} / 提示 {ct.get("info", 0)}）· 含严重事件图像 {c.get("images_with_critical", 0)} 张。</p>
      <div class="links"><a href="{html.escape(c.get("dashboard_rel", ""))}">打开走廊巡检看板 ↗</a><a href="{html.escape(c.get("report_rel", ""))}">原始 JSON ↗</a></div>
    </div>
    <div class="track">
      <h2>轨道 B · 绝缘子缺陷候选</h2>
      <p>批次：{html.escape(str(i.get("source_name", "—")))} · 含缺陷候选图像 {it.get("with_defect", 0)} / {it.get("images", 0)} 张 · defect 框 {it.get("defects", 0)} 个（严重 {it.get("critical", 0)} / 关注 {it.get("warn", 0)}）· 绝缘子串 {it.get("insulators", 0)} 个。</p>
      <div class="links"><a href="{html.escape(i.get("dashboard_rel", ""))}">打开绝缘子巡检看板 ↗</a><a href="{html.escape(i.get("report_rel", ""))}">原始 JSON ↗</a></div>
    </div>
  </div>

  <h2 class="section-title">统一复核队列（按分数 / 置信度排序）</h2>
  <div class="table-wrap">
    <table>
      <thead><tr>
        <th>优先级</th><th>标注图</th><th>来源</th><th>目标 / 问题</th>
        <th>分数 / 置信度</th><th>复核状态</th><th>报告</th>
      </tr></thead>
      <tbody>
{rows_html}
      </tbody>
    </table>
  </div>
  <footer>优先级 P1 表示严重条目。队列按各轨道输出的 0–100 分数 / 置信度做统一展示排序，仅用于演示复核入口；两条轨道使用不同数据集与模型，分值不代表可比的现场风险，也不能作为验收依据。</footer>
</div>
</body>
</html>
"""


def write_sortie_outputs(out_dir: str | Path, report: dict[str, Any]) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "sortie_report.json"
    html_path = out / "index.html"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(render_sortie_html(report), encoding="utf-8")
    return {
        "sortie_report_json": str(report_path),
        "sortie_html": str(html_path),
    }
