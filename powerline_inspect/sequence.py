"""多帧巡检时序聚合：按类别与位置 IoU/中心距把相邻帧事件关联为 track。"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

LEVEL_RANK = {"none": 0, "info": 1, "warn": 2, "critical": 3}
LEVEL_LABEL = {"critical": "严重", "warn": "关注", "info": "提示", "none": "无"}


def _norm_bbox(event: dict[str, Any], width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in event["bbox_px"]]
    return x1 / width, y1 / height, x2 / width, y2 / height


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def associate_frames(
    frames: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.25,
    max_center_gap: float = 0.08,
) -> list[dict[str, Any]]:
    """把相邻帧的同类事件关联成 track（贪心一对一）。

    frames: [{"id","timestamp_s","image_size":[w,h],"events":[event,...]}, ...]
    event 需含 class_name, confidence, bbox_px, risk_score, level, inside_corridor。
    """
    if not (0 <= iou_threshold <= 1):
        raise ValueError("iou_threshold 必须在 0..1 内")
    if max_center_gap <= 0:
        raise ValueError("max_center_gap 必须为正数")

    tracks: list[dict[str, Any]] = []
    active: list[tuple[dict[str, Any], tuple[float, float, float, float]]] = []

    for fidx, frame in enumerate(frames):
        width, height = [int(v) for v in frame["image_size"]]
        if width <= 0 or height <= 0:
            raise ValueError("frame image_size 必须为正数")
        events = list(frame.get("events", []))
        norm_boxes = [_norm_bbox(e, width, height) for e in events]
        used_events: set[int] = set()
        next_active: list[tuple[dict[str, Any], tuple[float, float, float, float]]] = []

        # 贪心：按事件风险分从高到低，优先匹配最佳 active track
        order = sorted(range(len(events)),
                       key=lambda i: -float(events[i].get("risk_score", 0.0)))
        for eidx in order:
            event = events[eidx]
            box = norm_boxes[eidx]
            cx, cy = _center(box)
            best = None
            best_val = -1.0
            for tidx, (track, last_box) in enumerate(active):
                if track["class_name"] != str(event.get("class_name", "")):
                    continue
                iou = _iou(box, last_box)
                lcx, lcy = _center(last_box)
                gap = ((cx - lcx) ** 2 + (cy - lcy) ** 2) ** 0.5
                if iou < iou_threshold and gap > max_center_gap:
                    continue
                val = iou + max(0.0, 1.0 - gap / max_center_gap) * 0.05
                if val > best_val:
                    best_val = val
                    best = tidx
            if best is None:
                track = {
                    "track_id": f"T{len(tracks) + 1:02d}",
                    "class_name": str(event.get("class_name", "")),
                    "start_frame": fidx,
                    "end_frame": fidx,
                    "frame_count": 1,
                    "frame_ids": [str(frame.get("id", f"frame_{fidx:02d}"))],
                    "start_time_s": frame.get("timestamp_s"),
                    "end_time_s": frame.get("timestamp_s"),
                    "max_level": str(event.get("level", "info")),
                    "peak_score": round(float(event.get("risk_score", 0.0)), 1),
                    "max_confidence": round(float(event.get("confidence", 0.0)), 4),
                    "confidence_sum": float(event.get("confidence", 0.0)),
                    "inside_frames": 1 if event.get("inside_corridor") else 0,
                    "first_bbox_norm": [round(v, 5) for v in box],
                    "last_bbox_norm": [round(v, 5) for v in box],
                }
                tracks.append(track)
                next_active.append((track, box))
                used_events.add(eidx)
            else:
                track, _ = active[best]
                conf = float(event.get("confidence", 0.0))
                track["end_frame"] = fidx
                track["frame_count"] += 1
                track["frame_ids"].append(str(frame.get("id", f"frame_{fidx:02d}")))
                track["end_time_s"] = frame.get("timestamp_s")
                event_level = str(event.get("level", "info"))
                if LEVEL_RANK.get(event_level, 0) > LEVEL_RANK.get(track["max_level"], 0):
                    track["max_level"] = event_level
                track["peak_score"] = max(track["peak_score"], round(float(event.get("risk_score", 0.0)), 1))
                track["max_confidence"] = max(track["max_confidence"], round(conf, 4))
                track["confidence_sum"] += conf
                if event.get("inside_corridor"):
                    track["inside_frames"] += 1
                track["last_bbox_norm"] = [round(v, 5) for v in box]
                next_active.append((track, box))
                active.pop(best)
                used_events.add(eidx)

        # 当前帧未匹配上的 active track 结束生命周期
        active = next_active

    for track in tracks:
        track["persistent"] = track["frame_count"] >= 2
        track["mean_confidence"] = round(
            track.pop("confidence_sum") / max(1, track["frame_count"]), 4
        )
    tracks.sort(key=lambda t: (
        -LEVEL_RANK.get(t["max_level"], 0),
        -t["frame_count"],
        -t["peak_score"],
        t["track_id"],
    ))
    return tracks


def build_sequence_report(
    name: str,
    frames: list[dict[str, Any]],
    tracks: list[dict[str, Any]],
    generated_at: str,
) -> dict[str, Any]:
    total_events = sum(int(f.get("event_count", len(f.get("events", [])))) for f in frames)
    with_critical = sum(
        1 for f in frames
        if f.get("summary", {}).get("max_level") == "critical"
        or f.get("max_level") == "critical"
    )
    persistent = sum(1 for t in tracks if t.get("persistent"))
    critical_tracks = sum(1 for t in tracks if t.get("max_level") == "critical")
    return {
        "project": "powerline-uav-inspection",
        "report_type": "sequence",
        "name": name,
        "generated_at": generated_at,
        "totals": {
            "frames": len(frames),
            "frames_with_critical": with_critical,
            "events": total_events,
            "tracks": len(tracks),
            "persistent_tracks": persistent,
            "critical_tracks": critical_tracks,
            "merged_events": max(0, total_events - len(tracks)),
        },
        "frames": frames,
        "tracks": tracks,
        "human_review_required": True,
        "scope_note": (
            "本页用于演示相邻帧的时序关联与跨帧去重逻辑；仓库演示序列由同一张公开"
            "样例图平移裁剪生成，不是真实飞行视频，也不能代表多目标跟踪精度。"
            "轨道 A 仍是 VisDrone 交通目标走廊代理，不检测电力设备本体缺陷；"
            "GSD 与缓冲区为演示假设值。"
        ),
    }


def _badge(level: str) -> str:
    label = LEVEL_LABEL.get(level, level)
    return f'<span class="badge b-{html.escape(level)}">{html.escape(label)}</span>'


def render_timeline_html(report: dict[str, Any]) -> str:
    t = report["totals"]
    title = f"多帧巡检时序聚合 · {report.get('name', 'demo')}"
    frame_cards: list[str] = []
    for f in report["frames"]:
        s = f.get("summary", {})
        counts = s.get("counts", {})
        frame_cards.append(
            '<div class="frame-card">'
            f'<img loading="lazy" src="{html.escape(f.get("annotated_rel", ""))}" alt="{html.escape(str(f.get("id", "")))} 标注图">'
            f'<div class="frame-meta"><b>{html.escape(str(f.get("id", "")))}</b>'
            f'<span>{html.escape(str(f.get("timestamp_s", "")))} s</span></div>'
            f'<div class="frame-counts"><span class="n-crit">{counts.get("critical", 0)}</span> / '
            f'<span class="n-warn">{counts.get("warn", 0)}</span> / '
            f'<span class="n-info">{counts.get("info", 0)}</span></div>'
            f'<a class="link" href="{html.escape(f.get("report_rel", ""))}">JSON</a>'
            '</div>'
        )
    track_rows: list[str] = []
    for tr in report["tracks"]:
        frames_txt = f'{tr["start_frame"] + 1} → {tr["end_frame"] + 1}'
        times = f'{tr.get("start_time_s")}–{tr.get("end_time_s")} s'
        persistent = '<span class="persistent">跨帧持续</span>' if tr.get("persistent") else '<span class="single">单帧</span>'
        track_rows.append(
            "<tr>"
            f'<td class="mono">{html.escape(tr["track_id"])}</td>'
            f'<td><b>{html.escape(tr["class_name"])}</b></td>'
            f'<td>{_badge(tr["max_level"])}</td>'
            f'<td><span class="score">{tr["peak_score"]:.1f}</span></td>'
            f'<td><b>{tr["frame_count"]}</b> 帧<br><span class="muted">帧 {frames_txt} · {html.escape(times)}</span></td>'
            f'<td>{persistent}</td>'
            f'<td class="muted">{html.escape(", ".join(tr.get("frame_ids", [])))}</td>'
            "</tr>"
        )
    rows_html = "\n".join(track_rows) or '<tr><td colspan="7" class="muted">序列中没有命中事件。</td></tr>'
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
  header {{ border-bottom:1px solid var(--line); padding-bottom:18px; margin-bottom:20px; }}
  .kicker {{ color:var(--warn); font-size:12px; letter-spacing:.16em; text-transform:uppercase; }}
  h1 {{ margin:8px 0 6px; font-size:26px; }}
  .sub {{ color:var(--muted); font-size:13px; line-height:1.6; margin:0; }}
  .cards {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:20px 0 18px; }}
  .card {{ background:linear-gradient(160deg,var(--panel),#0e1829); border:1px solid var(--line);
    border-radius:12px; padding:14px 16px; }}
  .card .label {{ color:var(--muted); font-size:12px; }}
  .card .value {{ display:block; font-size:28px; font-weight:700; margin-top:4px; }}
  .card .hint {{ color:var(--muted); font-size:11px; margin-top:2px; }}
  .warnbox {{ border:1px solid #5a4520; background:#201a0e; color:#f3d9ad;
    border-radius:10px; padding:12px 14px; font-size:12px; line-height:1.65; margin-bottom:18px; }}
  .section-title {{ font-size:15px; margin:20px 0 10px; }}
  .frames {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }}
  .frame-card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px;
    padding:10px; }}
  .frame-card img {{ width:100%; aspect-ratio:16/9; object-fit:cover; border-radius:8px;
    border:1px solid var(--line); display:block; background:#0a101b; }}
  .frame-meta {{ display:flex; justify-content:space-between; margin-top:8px; font-size:12px; }}
  .frame-meta span {{ color:var(--muted); font-family:ui-monospace,Menlo,monospace; font-size:11px; }}
  .frame-counts {{ color:var(--muted); font-size:11px; margin-top:4px; font-family:ui-monospace,Menlo,monospace; }}
  .table-wrap {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; overflow:auto; }}
  table {{ width:100%; border-collapse:collapse; min-width:850px; }}
  th {{ text-align:left; font-size:11px; letter-spacing:.06em; color:var(--muted);
    font-weight:600; padding:12px; border-bottom:1px solid var(--line); }}
  td {{ padding:12px; border-bottom:1px solid #1a2940; vertical-align:middle; font-size:13px; }}
  tr:last-child td {{ border-bottom:none; }}
  tr:hover td {{ background:#15233a; }}
  .mono {{ font-family:ui-monospace,Menlo,Consolas,monospace; font-size:12px; color:#cfe0f6; }}
  .muted {{ color:var(--muted); font-size:11px; }}
  .badge {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:11px; font-weight:700; }}
  .b-critical {{ background:rgba(255,91,91,.16); color:var(--crit); border:1px solid rgba(255,91,91,.45); }}
  .b-warn {{ background:rgba(255,161,61,.16); color:var(--warn); border:1px solid rgba(255,161,61,.45); }}
  .b-info {{ background:rgba(88,196,255,.14); color:var(--info); border:1px solid rgba(88,196,255,.4); }}
  .b-none {{ background:rgba(48,209,139,.12); color:var(--ok); border:1px solid rgba(48,209,139,.35); }}
  .score {{ font-weight:800; font-size:15px; color:var(--crit); }}
  .n-crit {{ color:var(--crit); }} .n-warn {{ color:var(--warn); }} .n-info {{ color:var(--info); }}
  .persistent {{ display:inline-block; padding:3px 8px; border-radius:999px; font-size:11px;
    color:var(--ok); background:rgba(48,209,139,.12); border:1px solid rgba(48,209,139,.35); }}
  .single {{ display:inline-block; padding:3px 8px; border-radius:999px; font-size:11px;
    color:var(--muted); background:rgba(138,160,187,.1); border:1px solid rgba(138,160,187,.3); }}
  .link {{ color:var(--info); text-decoration:none; font-size:12px; }}
  footer {{ color:var(--muted); font-size:11px; line-height:1.7; margin-top:16px; }}
  @media (max-width:760px) {{ .cards {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
    .frames {{ grid-template-columns:1fr; }} h1 {{ font-size:21px; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="kicker">Powerline Corridor Inspection · Temporal Aggregation</div>
    <h1>{html.escape(title)}</h1>
    <p class="sub">生成时间：{html.escape(report["generated_at"])} · 相邻帧同类事件按 IoU / 中心距关联 · 所有结果需人工复核</p>
  </header>

  <div class="cards">
    <div class="card"><span class="label">巡检帧</span><span class="value">{t["frames"]}</span><span class="hint">含严重事件 {t["frames_with_critical"]} 帧</span></div>
    <div class="card"><span class="label">逐帧事件</span><span class="value">{t["events"]}</span><span class="hint">已过滤走廊缓冲区外目标</span></div>
    <div class="card"><span class="label">聚合后 track</span><span class="value">{t["tracks"]}</span><span class="hint">跨帧持续 {t["persistent_tracks"]} 条</span></div>
    <div class="card"><span class="label">跨帧合并事件</span><span class="value" style="color:var(--ok)">{t["merged_events"]}</span><span class="hint">逐帧事件 − track 数</span></div>
  </div>

  <div class="warnbox">{html.escape(report["scope_note"])}</div>

  <h2 class="section-title">帧序列</h2>
  <div class="frames">
{''.join(frame_cards)}
  </div>

  <h2 class="section-title">聚合 Track（按等级 → 持续帧数 → 峰值分数）</h2>
  <div class="table-wrap">
    <table>
      <thead><tr>
        <th>Track</th><th>类别</th><th>最高等级</th><th>峰值分</th>
        <th>持续帧</th><th>状态</th><th>覆盖帧</th>
      </tr></thead>
      <tbody>
{rows_html}
      </tbody>
    </table>
  </div>
  <footer>图例：红框 critical（≥70）· 橙框 warn（40–69.9）· 蓝框 info（&lt;40）。本演示序列为单图平移裁剪构造，仅用于验证关联与去重代码；不代表真实视频跟踪精度。</footer>
</div>
</body>
</html>
"""


def write_sequence_outputs(out_dir: str | Path, report: dict[str, Any]) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "sequence_report.json"
    html_path = out / "index.html"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(render_timeline_html(report), encoding="utf-8")
    return {
        "sequence_report_json": str(report_path),
        "timeline_html": str(html_path),
    }
