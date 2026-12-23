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
    sequence: dict[str, Any] | None = None,
    failure_gallery_rel: str | None = None,
    name: str = "demo_sortie",
    generated_at: str = "",
    corridor_root: str = "../batch",
    insulator_root: str = "../insulator_batch",
    sequence_root: str = "../sequence",
    max_each: int = 4,
) -> dict[str, Any]:
    queue = pick_review_queue(
        corridor, insulator, corridor_root=corridor_root,
        insulator_root=insulator_root, max_each=max_each,
    )
    c_tot = corridor.get("totals", {})
    i_tot = insulator.get("totals", {})
    sequence_block = None
    seq_tot: dict[str, Any] = {}
    if sequence is not None:
        seq_tot = sequence.get("totals", {})
        sequence_block = {
            "source_name": sequence.get("name", ""),
            "totals": seq_tot,
            "dashboard_rel": f"{sequence_root.rstrip('/')}/index.html",
            "report_rel": f"{sequence_root.rstrip('/')}/sequence_report.json",
        }
    report = {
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
            "sequence_frames": int(seq_tot.get("frames", 0)),
            "sequence_tracks": int(seq_tot.get("tracks", 0)),
            "sequence_persistent": int(seq_tot.get("persistent_tracks", 0)),
        },
        "human_review_required": True,
        "scope_note": (
            "本复核单将两个独立演示批次的输出汇总到同一页面，仅用于演示"
            "统一复核入口；轨道 A 是 VisDrone 交通目标走廊代理，轨道 B 是 "
            "CPLID 公开数据集微调结果，两者不是同一次真实巡检，指标不混用，"
            "所有条目均需人工复核。"
        ),
    }
    if sequence_block is not None:
        report["sequence"] = sequence_block
        report["scope_note"] += (
            " 多帧时序串联仅用于验证跨帧关联与去重逻辑，不是真实飞行视频，"
            "也不代表多目标跟踪精度。"
        )
    if failure_gallery_rel:
        report["failure_gallery"] = {"index_rel": failure_gallery_rel}
    return report


def _badge(track: str) -> str:
    label = TRACK_LABEL.get(track, track)
    cls = "b-a" if track == "corridor" else "b-b"
    return f'<span class="track-badge {cls}">{html.escape(label)}</span>'


def render_review_script(report: dict[str, Any]) -> str:
    """浏览器本地复核状态脚本：筛选、标记、导出，并可导入本地服务导出的台账 JSON（不写回服务器）。"""
    report_name = json.dumps(report.get("name", "demo"), ensure_ascii=False)
    js = r"""
(function () {
  const reportName = __REPORT_NAME__;
  const STORAGE_KEY = "powerline-review:" + reportName;
  const tbody = document.getElementById("review-tbody");
  const filterBtns = Array.from(document.querySelectorAll(".filter-btn[data-filter]"));
  const trackBtns = Array.from(document.querySelectorAll(".track-btn[data-track-filter]"));
  const progressEl = document.getElementById("review-progress");
  const exportBtn = document.getElementById("export-review");
  const resetBtn = document.getElementById("reset-review");
  const importBtn = document.getElementById("import-service");
  const importInput = document.getElementById("import-service-file");
  const importStatus = document.getElementById("import-status");
  const STATUSES = ["pending", "verified", "flagged"];
  let state = {};
  try { state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}") || {}; } catch (e) { state = {}; }
  let filter = "all";
  let trackFilter = "all";
  function currentRows() { return Array.from(document.querySelectorAll("#review-tbody tr[data-track]")); }
  const keyOf = row => row.dataset.track + ":" + row.dataset.id;
  function save() { try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch (e) {} }
  function rowStatus(row) { return row.dataset.status || "pending"; }
  function applySaved(row) {
    const saved = state[keyOf(row)];
    const initial = STATUSES.includes(row.dataset.initialStatus) ? row.dataset.initialStatus : "pending";
    row.dataset.status = saved && STATUSES.includes(saved.status) ? saved.status : initial;
    const sel = row.querySelector(".review-status");
    if (sel) { sel.value = row.dataset.status; sel.className = "review-status status-" + row.dataset.status; }
  }
  function update() {
    let verified = 0, flagged = 0, shown = 0;
    const rows = currentRows();
    rows.forEach(row => {
      const st = rowStatus(row);
      if (st === "verified") verified += 1;
      else if (st === "flagged") flagged += 1;
      const sel = row.querySelector(".review-status");
      if (sel) { sel.value = st; sel.className = "review-status status-" + st; }
      row.classList.toggle("is-verified", st === "verified");
      row.classList.toggle("is-flagged", st === "flagged");
      const statusOk = filter === "all" || (filter === "pending" ? st === "pending" : st === filter);
      const trackOk = trackFilter === "all" || row.dataset.track === trackFilter;
      const show = statusOk && trackOk;
      if (show) shown += 1;
      row.style.display = show ? "" : "none";
    });
    if (progressEl) progressEl.textContent = "已复核 " + verified + " / " + rows.length +
      (flagged ? " · 存疑 " + flagged : "") +
      (shown < rows.length ? " · 显示 " + shown + " / " + rows.length : "");
    filterBtns.forEach(btn => btn.classList.toggle("active", btn.dataset.filter === filter));
    trackBtns.forEach(btn => btn.classList.toggle("active", btn.dataset.trackFilter === trackFilter));
  }
  if (tbody) {
    tbody.addEventListener("change", event => {
      const sel = event.target.closest(".review-status");
      if (!sel) return;
      const row = sel.closest("tr[data-track]");
      if (!row) return;
      row.dataset.status = sel.value;
      state[keyOf(row)] = {status: sel.value, updated_at: new Date().toISOString()};
      save();
      update();
    });
  }
  currentRows().forEach(applySaved);
  filterBtns.forEach(btn => btn.addEventListener("click", () => { filter = btn.dataset.filter; update(); }));
  trackBtns.forEach(btn => btn.addEventListener("click", () => { trackFilter = btn.dataset.trackFilter; update(); }));

  function cell(text, cls) {
    const td = document.createElement("td");
    if (cls) td.className = cls;
    td.textContent = text;
    return td;
  }
  function addServiceRow(item) {
    if (!item || typeof item !== "object") return false;
    const track = item.track === "corridor" ? "corridor" : "insulator";
    const id = String(item.review_id || item.id || "").trim();
    if (!id) return false;
    if (currentRows().some(r => keyOf(r) === track + ":" + id)) return false;
    const validStatus = STATUSES.includes(item.review_status) ? item.review_status : "pending";
    const tr = document.createElement("tr");
    tr.dataset.track = track; tr.dataset.id = id; tr.dataset.status = validStatus;
    tr.dataset.initialStatus = validStatus; tr.dataset.origin = "service";
    tr.appendChild(cell("P1", "prio"));
    const thumb = document.createElement("td"); thumb.className = "thumb-cell";
    const t1 = document.createElement("span"); t1.className = "muted"; t1.textContent = "本地服务条目"; thumb.appendChild(t1);
    thumb.appendChild(document.createElement("br"));
    const t2 = document.createElement("span"); t2.className = "muted"; t2.textContent = "无在线标注图"; thumb.appendChild(t2);
    tr.appendChild(thumb);
    const src = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "track-badge " + (track === "corridor" ? "b-a" : "b-b");
    badge.textContent = track === "corridor" ? "轨道 A · 走廊外部隐患" : "轨道 B · 绝缘子缺陷";
    src.appendChild(badge); src.appendChild(document.createElement("br"));
    const detail = document.createElement("span"); detail.className = "muted"; detail.textContent = String(item.detail || "");
    src.appendChild(detail);
    if (item.review_note) {
      src.appendChild(document.createElement("br"));
      const note = document.createElement("span"); note.className = "muted"; note.textContent = "备注：" + item.review_note;
      src.appendChild(note);
    }
    tr.appendChild(src);
    const idTd = document.createElement("td");
    const idSpan = document.createElement("span"); idSpan.className = "mono"; idSpan.textContent = id; idTd.appendChild(idSpan);
    idTd.appendChild(document.createElement("br"));
    const issue = document.createElement("span"); issue.className = "muted"; issue.textContent = String(item.issue || ""); idTd.appendChild(issue);
    tr.appendChild(idTd);
    const scoreTd = document.createElement("td");
    const sc = Number(item.score);
    const scSpan = document.createElement("span"); scSpan.className = "score"; scSpan.textContent = Number.isFinite(sc) ? sc.toFixed(1) : "—";
    scoreTd.appendChild(scSpan); scoreTd.appendChild(document.createElement("br"));
    const ml = document.createElement("span"); ml.className = "muted"; ml.textContent = String(item.metric_label || ""); scoreTd.appendChild(ml);
    tr.appendChild(scoreTd);
    const stTd = document.createElement("td");
    const sel = document.createElement("select"); sel.className = "review-status status-" + validStatus;
    sel.setAttribute("aria-label", "复核状态：" + id);
    [["pending", "待复核"], ["verified", "已复核"], ["flagged", "存疑"]].forEach(pair => {
      const opt = document.createElement("option"); opt.value = pair[0]; opt.textContent = pair[1]; sel.appendChild(opt);
    });
    sel.value = validStatus; stTd.appendChild(sel); tr.appendChild(stTd);
    const repTd = document.createElement("td");
    const rep = document.createElement("span"); rep.className = "muted";
    rep.textContent = item.inspected_at ? "服务台账" : "—";
    if (item.inspected_at) rep.title = String(item.inspected_at);
    repTd.appendChild(rep); tr.appendChild(repTd);
    tbody.appendChild(tr);
    return true;
  }
  function importText(text) {
    let data;
    try { data = JSON.parse(String(text || "")); } catch (e) { throw new Error("不是合法 JSON"); }
    if (!data || data.report_type !== "service_review_ledger" || !Array.isArray(data.review_queue)) {
      throw new Error("需要服务导出的 service_review_ledger JSON（含 review_queue）");
    }
    let added = 0, skipped = 0;
    data.review_queue.forEach(item => { if (addServiceRow(item)) added += 1; else skipped += 1; });
    currentRows().forEach(applySaved);
    update();
    return {added: added, skipped: skipped};
  }
  if (importBtn && importInput) {
    importBtn.addEventListener("click", () => { importInput.value = ""; importInput.click(); });
    importInput.addEventListener("change", () => {
      const file = importInput.files && importInput.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const res = importText(String(reader.result || ""));
          if (importStatus) importStatus.textContent = "已导入服务台账 " + res.added + " 条" +
            (res.skipped ? "（跳过 " + res.skipped + " 条重复或无效）" : "") + " · 仅本页浏览器内显示";
        } catch (err) {
          if (importStatus) importStatus.textContent = "导入失败：" + err.message;
        }
      };
      reader.onerror = () => { if (importStatus) importStatus.textContent = "导入失败：读取文件出错"; };
      reader.readAsText(file);
    });
  }
  if (exportBtn) exportBtn.addEventListener("click", () => {
    const payload = {
      report: reportName,
      exported_at: new Date().toISOString(),
      items: currentRows().map(row => ({
        track: row.dataset.track,
        id: row.dataset.id,
        origin: row.dataset.origin || "demo",
        status: rowStatus(row),
        updated_at: (state[keyOf(row)] || {}).updated_at || null
      }))
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {type: "application/json"});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "review_state_" + reportName.replace(/[^A-Za-z0-9_.-]+/g, "_") + ".json";
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  if (resetBtn) resetBtn.addEventListener("click", () => {
    state = {};
    currentRows().forEach(row => { row.dataset.status = "pending"; });
    save();
    update();
  });
  update();
})();
"""
    return "<script>" + js.replace("__REPORT_NAME__", report_name) + "</script>"


def render_sortie_html(report: dict[str, Any]) -> str:
    t = report["totals"]
    c = report["corridor"]
    i = report["insulator"]
    ct, it = c["totals"], i["totals"]
    seq = report.get("sequence")
    seq_html = ""
    seq_links = ""
    if seq:
        st = seq.get("totals", {})
        seq_html = (
            f'<p class="seq-line">多帧时序：{st.get("frames", 0)} 帧 / {st.get("events", 0)} 事件 → '
            f'{st.get("tracks", 0)} 条 track（{st.get("persistent_tracks", 0)} 条跨帧持续，'
            f'合并 {st.get("merged_events", 0)} 个重复事件）。</p>'
        )
        seq_links = (
            f'<a href="{html.escape(seq.get("dashboard_rel", ""))}">多帧时序看板 ↗</a>'
            f'<a href="{html.escape(seq.get("report_rel", ""))}">时序 JSON ↗</a>'
        )
    failure = report.get("failure_gallery")
    failure_link = (
        '<div class="head-links">'
        '<a class="failure-link" href="eval/index.html">走廊验证集评估（548 张 · 泄漏审计）↗</a>'
    )
    if failure and failure.get("index_rel"):
        failure_link += (
            f'<a class="failure-link" href="{html.escape(failure["index_rel"])}">'
            '已知失败样例（2 漏检 + 1 多框）↗</a>'
        )
    failure_link += '</div>'
    rows: list[str] = []
    for idx, item in enumerate(report["review_queue"], start=1):
        item_id = html.escape(str(item["id"]), quote=True)
        rows.append(
            f'<tr data-track="{html.escape(str(item["track"]), quote=True)}" '
            f'data-id="{item_id}" data-status="pending">'
            f'<td class="prio">P1</td>'
            f'<td class="thumb-cell"><img class="thumb" loading="lazy" '
            f'src="{html.escape(item["annotated_rel"])}" alt="{item_id} 标注图"></td>'
            f'<td>{_badge(item["track"])}<br><span class="muted">{html.escape(item["detail"])}</span></td>'
            f'<td><span class="mono">{item_id}</span><br>'
            f'<span class="muted">{html.escape(item["issue"])}</span></td>'
            f'<td><span class="score">{item["score"]:.1f}</span><br>'
            f'<span class="muted">{html.escape(item["metric_label"])}</span></td>'
            f'<td><select class="review-status status-pending" aria-label="复核状态：{item_id}">'
            f'<option value="pending">待复核</option><option value="verified">已复核</option>'
            f'<option value="flagged">存疑</option></select></td>'
            f'<td><a class="link" href="{html.escape(item["report_rel"])}">JSON</a></td>'
            "</tr>"
        )
    rows_html = "\n".join(rows) or '<tr><td colspan="7" class="muted">本次没有需要立即复核的严重条目。</td></tr>'
    script_html = render_review_script(report)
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
  .track p.seq-line {{ color:#b7c7dc; margin-top:-2px; }}
  .track .links a {{ color:var(--info); font-size:12px; text-decoration:none; margin-right:12px; }}
  .section-title {{ font-size:15px; margin:0 0 8px; }}
  .queue-head {{ display:flex; justify-content:space-between; align-items:baseline; gap:10px; flex-wrap:wrap; }}
  .failure-link {{ color:var(--info); font-size:12px; text-decoration:none; }}
  .failure-link:hover {{ text-decoration:underline; }}
  .head-links {{ display:flex; gap:12px; flex-wrap:wrap; align-items:baseline; }}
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
  .review-toolbar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center;
    justify-content:space-between; margin:0 0 10px; }}
  .filters, .review-actions {{ display:flex; gap:7px; align-items:center; flex-wrap:wrap; }}
  .filter-btn, .track-btn, .action-btn {{ appearance:none; background:var(--panel); color:var(--text);
    border:1px solid var(--line); border-radius:8px; padding:7px 11px; font-size:12px; cursor:pointer; }}
  .filter-btn:hover, .track-btn:hover, .action-btn:hover {{ border-color:#4b5a6b; }}
  .filter-btn.active {{ border-color:var(--warn); color:var(--warn); background:rgba(255,161,61,.10); }}
  .track-btn.active {{ border-color:var(--info); color:var(--info); background:rgba(88,196,255,.10); }}
  .action-btn.ghost {{ color:var(--muted); }}
  .review-actions a.action-btn {{ text-decoration:none; }}
  #import-status {{ font-size:11px; color:var(--muted); max-width:100%; }}
  tr[data-origin="service"] td {{ background:rgba(88,196,255,.045); }}
  .filter-sep {{ color:#4b5a6b; padding:0 1px; }}
  .progress {{ color:var(--muted); font-size:12px; margin-right:3px; }}
  .review-status {{ appearance:none; background:#10151c; color:var(--warn);
    border:1px solid rgba(255,161,61,.4); border-radius:999px; padding:5px 10px;
    font-size:11px; font-weight:600; cursor:pointer; }}
  .review-status.status-verified {{ color:var(--ok); border-color:rgba(48,209,139,.5); background:rgba(48,209,139,.12); }}
  .review-status.status-flagged {{ color:var(--crit); border-color:rgba(255,107,107,.5); background:rgba(255,107,107,.12); }}
  tr.is-verified td {{ background:rgba(48,209,139,.045); }}
  tr.is-flagged td {{ background:rgba(255,107,107,.05); }}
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
      {seq_html}
      <div class="links">{seq_links}<a href="{html.escape(c.get("dashboard_rel", ""))}">打开走廊巡检看板 ↗</a><a href="{html.escape(c.get("report_rel", ""))}">原始 JSON ↗</a></div>
    </div>
    <div class="track">
      <h2>轨道 B · 绝缘子缺陷候选</h2>
      <p>批次：{html.escape(str(i.get("source_name", "—")))} · 含缺陷候选图像 {it.get("with_defect", 0)} / {it.get("images", 0)} 张 · defect 框 {it.get("defects", 0)} 个（严重 {it.get("critical", 0)} / 关注 {it.get("warn", 0)}）· 绝缘子串 {it.get("insulators", 0)} 个。</p>
      <div class="links"><a href="{html.escape(i.get("dashboard_rel", ""))}">打开绝缘子巡检看板 ↗</a><a href="{html.escape(i.get("report_rel", ""))}">原始 JSON ↗</a></div>
    </div>
  </div>

  <div class="queue-head">
    <h2 class="section-title">统一复核队列（按分数 / 置信度排序）</h2>
    {failure_link}
  </div>
  <div class="review-toolbar">
    <div class="filters">
      <button type="button" class="filter-btn active" data-filter="all">全部</button>
      <button type="button" class="filter-btn" data-filter="pending">待复核</button>
      <button type="button" class="filter-btn" data-filter="verified">已复核</button>
      <button type="button" class="filter-btn" data-filter="flagged">存疑</button>
      <span class="filter-sep" aria-hidden="true">·</span>
      <button type="button" class="track-btn active" data-track-filter="all">全部轨道</button>
      <button type="button" class="track-btn" data-track-filter="corridor">轨道 A</button>
      <button type="button" class="track-btn" data-track-filter="insulator">轨道 B</button>
    </div>
    <div class="review-actions">
      <span id="review-progress" class="progress">已复核 0 / {len(report["review_queue"])}</span>
      <button type="button" id="export-review" class="action-btn">导出复核 JSON</button>
      <button type="button" id="import-service" class="action-btn">导入服务台账 JSON</button>
      <input type="file" id="import-service-file" accept="application/json,.json" style="display:none">
      <a class="action-btn ghost" href="service_review_export.example.json" download>示例服务台账</a>
      <button type="button" id="reset-review" class="action-btn ghost">重置</button>
      <span id="import-status" class="progress"></span>
    </div>
  </div>
  <div class="table-wrap">
    <table>
      <thead><tr>
        <th>优先级</th><th>标注图</th><th>来源</th><th>目标 / 问题</th>
        <th>分数 / 置信度</th><th>复核状态</th><th>报告</th>
      </tr></thead>
      <tbody id="review-tbody">
{rows_html}
      </tbody>
    </table>
  </div>
  <footer>优先级 P1 表示严重条目。队列按各轨道输出的 0–100 分数 / 置信度做统一展示排序，仅用于演示复核入口；两条轨道使用不同数据集与模型，分值不代表可比的现场风险，也不能作为验收依据。页面可导入本地服务导出的 service_review_ledger JSON（“示例服务台账”即一份真实导出），导入条目仅在当前浏览器内展示与标记，不上传服务器；导出的复核 JSON 可通过本地服务 POST /api/reviews/import 或脚本 apply_review_export.py 主动回写服务台账（未回写前不改变服务端）。</footer>
</div>
{script_html}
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
