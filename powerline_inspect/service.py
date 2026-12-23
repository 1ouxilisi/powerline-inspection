"""本地 HTTP 推理服务：单张绝缘子缺陷检测（标准库 http.server + 确定性规则）。

仅用于本地演示 / 远程调试验证，不含鉴权、HTTPS、队列与复核状态持久化。
"""
from __future__ import annotations

import base64
import io
import json
import re
import threading
import traceback
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

from .insulator import annotate_insulator_image, evaluate_defect_detections
from .quality import assess_image_quality
from .review_ledger import MAX_QUERY_LEN, VALID_STATUSES, ReviewLedger, sanitize_image_name

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_BATCH_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_BATCH_IMAGES = 50
MAX_BATCH_UNCOMPRESSED_BYTES = 128 * 1024 * 1024
BATCH_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
PAGE_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>绝缘子缺陷检测 · 本地推理服务</title>
<style>
  :root { --bg:#081218; --panel:#0f2028; --line:#203b45; --text:#e9f4f6; --muted:#86a3aa;
    --crit:#ff5b5b; --warn:#ffa13d; --info:#58c4ff; --ok:#30d18b; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }
  .wrap { max-width:980px; margin:0 auto; padding:28px 20px 48px; }
  header { border-bottom:1px solid var(--line); padding-bottom:16px; margin-bottom:20px; }
  .kicker { color:var(--info); font-size:12px; letter-spacing:.14em; }
  h1 { margin:8px 0 6px; font-size:24px; }
  .sub { color:var(--muted); font-size:13px; line-height:1.6; margin:0; }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:12px;
    padding:16px; margin-bottom:16px; }
  .row { display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
  input[type=file] { color:var(--text); }
  input[type=number] { width:86px; padding:6px 8px; border-radius:8px; border:1px solid var(--line);
    background:#0a171d; color:var(--text); }
  button { padding:8px 16px; border-radius:8px; border:1px solid #2c8fb8;
    background:#123847; color:var(--text); font-weight:600; cursor:pointer; }
  button:disabled { opacity:.55; cursor:wait; }
  .status { color:var(--muted); font-size:13px; }
  .grid { display:grid; grid-template-columns:1.1fr .9fr; gap:16px; }
  @media (max-width:760px) { .grid { grid-template-columns:1fr; } }
  #preview { width:100%; border-radius:10px; border:1px solid var(--line); display:none; background:#071015; }
  .metric { display:flex; justify-content:space-between; border-bottom:1px solid #1a333c;
    padding:8px 0; font-size:13px; }
  .metric:last-child { border-bottom:none; }
  .metric b { color:var(--text); }
  .crit { color:var(--crit); } .ok { color:var(--ok); } .warn { color:var(--warn); }
  pre { white-space:pre-wrap; word-break:break-word; font-size:11px; line-height:1.55;
    color:#cfe8ee; max-height:280px; overflow:auto; margin:0; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid #1a333c; vertical-align:middle; }
  th { color:var(--muted); font-weight:600; white-space:nowrap; }
  select, .note, .filter-q { padding:4px 6px; border-radius:6px; border:1px solid var(--line);
    background:#0a171d; color:var(--text); font-size:12px; }
  .note { width:150px; }
  .filter-q { width:200px; }
  button.small { padding:4px 10px; font-size:12px; }
  footer { color:var(--muted); font-size:11px; line-height:1.7; margin-top:16px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="kicker">POWERLINE INSPECTION · LOCAL HTTP SERVICE</div>
    <h1>绝缘子缺陷检测 · 本地上传演示</h1>
    <p class="sub">上传一张巡检图，服务端用当前 YOLO11n 权重推理并返回缺陷候选、质量提示与标注图。所有结果均需人工复核，不构成现场验收结论。</p>
  </header>

  <div class="panel">
    <div class="row">
      <input id="file" type="file" accept="image/*">
      <label>conf <input id="conf" type="number" min="0.05" max="0.95" step="0.05" value="0.35"></label>
      <button id="go">开始检测</button>
      <span id="status" class="status">等待选择图片</span>
    </div>
  </div>

  <div class="grid" id="result-grid" style="display:none">
    <div class="panel">
      <img id="preview" alt="模型标注结果">
    </div>
    <div class="panel">
      <div id="metrics"></div>
      <pre id="json" style="margin-top:12px"></pre>
    </div>
  </div>

  <div class="panel" id="batch-panel" style="margin-top:16px">
    <div class="row">
      <b>批量检测（ZIP）</b>
      <input id="zipfile" type="file" accept=".zip,application/zip">
      <button id="batch-go" type="button">批量检测</button>
      <span id="batch-status" class="status">最多 50 张；ZIP ≤ 32 MB；单张 ≤ 8 MB</span>
    </div>
    <pre id="batch-json" style="margin-top:10px; display:none"></pre>
  </div>

  <div class="panel" id="queue-panel" style="margin-top:16px">
    <div class="row" style="justify-content:space-between">
      <div><b>服务端复核台账</b> <span id="queue-summary" class="status">加载中…</span></div>
      <div class="row">
        <button id="refresh-btn" class="small" type="button">刷新</button>
        <button id="export-btn" class="small" type="button">导出复核 JSON</button>
        <button id="export-csv-btn" class="small" type="button">导出筛选 CSV</button>
        <button id="review-import-btn" class="small" type="button">导入复核 JSON</button>
        <input id="review-import-file" type="file" accept="application/json,.json" style="display:none">
      </div>
    </div>
    <div class="row" style="margin-top:10px">
      <label>状态 <select id="filter-status"><option value="">全部</option><option value="pending">待复核</option><option value="verified">已复核</option><option value="flagged">存疑</option></select></label>
      <label>轨道 <select id="filter-track"><option value="">全部</option><option value="corridor">走廊 A</option><option value="insulator">绝缘子 B</option></select></label>
      <input id="filter-q" class="filter-q" type="text" placeholder="搜索编号/图片/摘要/备注" maxlength="200">
      <button id="filter-btn" class="small" type="button">筛选</button>
      <button id="filter-reset" class="small" type="button">重置</button>
      <span id="filter-summary" class="status"></span>
    </div>
    <div style="overflow:auto; margin-top:10px">
      <table>
        <thead><tr><th>编号 / 轨道</th><th>图片</th><th>级别</th><th>摘要</th><th>质量</th><th>复核状态</th><th>备注</th><th></th></tr></thead>
        <tbody id="review-body"><tr><td colspan="8" class="status">加载中…</td></tr></tbody>
      </table>
    </div>
    <p id="review-import-status" class="status" style="margin:8px 0 0"></p>
    <p class="status" style="margin:8px 0 0">状态通过 POST /api/reviews/{id}/status 写回本地服务；默认仅内存保存，启动时加 --review-log 可落 JSON 文件。可从统一复核单导出复核 JSON 后在此导入（POST /api/reviews/import），仅更新已存在的服务条目。列表支持 status/track/q/limit/offset 筛选分页，CSV 导出（GET /api/reviews/export.csv）使用当前筛选条件。无鉴权，仅本机演示。</p>
  </div>

  <footer>接口：POST /api/inspect（图片二进制）· POST /api/inspect_batch（ZIP）· 复核台账：GET /api/reviews（status/track/q/limit/offset）、POST /api/reviews/{id}/status、POST /api/reviews/import、GET /api/reviews/export、GET /api/reviews/export.csv · 健康检查：GET /health<!--CORRIDOR_LINK-->。<br>
  边界：仅在 CPLID 公开数据集微调权重上做本地演示；缺陷部分含合成图像，验证集仅 170 张；服务未做鉴权/HTTPS/并发队列/多用户工单，不用于生产。</footer>
</div>
<script>
const fileEl = document.getElementById('file');
const confEl = document.getElementById('conf');
const btn = document.getElementById('go');
const statusEl = document.getElementById('status');
const preview = document.getElementById('preview');
const metrics = document.getElementById('metrics');
const jsonEl = document.getElementById('json');
const reviewBody = document.getElementById('review-body');
const queueSummary = document.getElementById('queue-summary');
const refreshBtn = document.getElementById('refresh-btn');
const exportBtn = document.getElementById('export-btn');
const exportCsvBtn = document.getElementById('export-csv-btn');
const filterStatus = document.getElementById('filter-status');
const filterTrack = document.getElementById('filter-track');
const filterQ = document.getElementById('filter-q');
const filterBtn = document.getElementById('filter-btn');
const filterReset = document.getElementById('filter-reset');
const filterSummary = document.getElementById('filter-summary');
const reviewImportBtn = document.getElementById('review-import-btn');
const reviewImportFile = document.getElementById('review-import-file');
const reviewImportStatus = document.getElementById('review-import-status');
const zipEl = document.getElementById('zipfile');
const batchBtn = document.getElementById('batch-go');
const batchStatus = document.getElementById('batch-status');
const batchJson = document.getElementById('batch-json');

function metric(label, value, cls) {
  const row = document.createElement('div');
  row.className = 'metric';
  const l = document.createElement('span'); l.textContent = label;
  const v = document.createElement('b'); v.textContent = value; if (cls) v.className = cls;
  row.appendChild(l); row.appendChild(v); return row;
}
btn.addEventListener('click', async () => {
  const file = fileEl.files && fileEl.files[0];
  if (!file) { statusEl.textContent = '请先选择一张图片'; return; }
  btn.disabled = true; statusEl.textContent = '推理中…';
  metrics.innerHTML = ''; jsonEl.textContent = ''; preview.style.display = 'none';
  try {
    const res = await fetch('/api/inspect?conf=' + encodeURIComponent(confEl.value || '0.35') +
      '&name=' + encodeURIComponent(file.name || ''), {
      method: 'POST', headers: { 'Content-Type': file.type || 'application/octet-stream' }, body: file
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || ('HTTP ' + res.status));
    preview.src = 'data:image/jpeg;base64,' + data.annotated_image_b64;
    preview.style.display = 'block';
    document.getElementById('result-grid').style.display = 'grid';
    const s = data.summary;
    metrics.appendChild(metric('缺陷候选', String(s.defect_count), s.defect_count > 0 ? 'crit' : 'ok'));
    metrics.appendChild(metric('严重 / 关注', s.critical_count + ' / ' + s.warn_count));
    metrics.appendChild(metric('绝缘子串', String(s.insulator_count)));
    metrics.appendChild(metric('图像质量', data.image_quality.status === 'ok' ? '正常' : data.image_quality.warning_codes.join(' / '), data.image_quality.status === 'ok' ? 'ok' : 'warn'));
    metrics.appendChild(metric('人工复核', '必需', 'warn'));
    const clean = Object.assign({}, data); delete clean.annotated_image_b64;
    jsonEl.textContent = JSON.stringify(clean, null, 2);
    statusEl.textContent = '完成 · 已登记 ' + data.review_id;
    await loadReviews();
  } catch (err) {
    statusEl.textContent = '失败：' + err.message;
  } finally {
    btn.disabled = false;
  }
});

function cell(text, cls) {
  const td = document.createElement('td');
  if (cls) td.className = cls;
  td.textContent = text;
  return td;
}
function levelLabel(level) {
  if (level === 'critical') return '严重';
  if (level === 'warn') return '关注';
  if (level === 'info') return '提示';
  return '无';
}
function reviewQuery() {
  const qs = new URLSearchParams();
  if (filterStatus.value) qs.set('status', filterStatus.value);
  if (filterTrack.value) qs.set('track', filterTrack.value);
  const q = (filterQ.value || '').trim();
  if (q) qs.set('q', q);
  return qs.toString();
}
async function loadReviews() {
  try {
    const qs = reviewQuery();
    const res = await fetch('/api/reviews' + (qs ? '?' + qs : ''));
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || ('HTTP ' + res.status));
    const t = data.totals;
    queueSummary.textContent = '共 ' + t.items + ' 条 · 待复核 ' + t.pending + ' · 已复核 ' + t.verified + ' · 存疑 ' + t.flagged;
    const sel = data.selection || {matched: data.items.length, returned: data.items.length, filters: {}};
    const active = !!(sel.filters && (sel.filters.status || sel.filters.track || sel.filters.q));
    filterSummary.textContent = active
      ? ('筛选匹配 ' + sel.matched + ' 条，显示 ' + sel.returned + ' 条')
      : ('显示 ' + sel.returned + ' / ' + t.items + ' 条');
    reviewBody.replaceChildren();
    if (!data.items.length) {
      const tr = document.createElement('tr');
      const td = cell(active ? '没有符合筛选条件的记录' : '暂无记录，上传图片完成检测后会登记到这里', 'status');
      td.colSpan = 8; tr.appendChild(td); reviewBody.appendChild(tr);
      return;
    }
    data.items.forEach(item => {
      const tr = document.createElement('tr');
      tr.appendChild(cell(item.review_id + ' · ' + (item.track === 'corridor' ? 'A' : 'B')));
      tr.appendChild(cell(item.image));
      const lv = cell(levelLabel(item.level));
      lv.className = item.level === 'critical' ? 'crit' : (item.level === 'warn' ? 'warn' : 'ok');
      tr.appendChild(lv);
      tr.appendChild(cell(item.detail || ''));
      const q = item.image_quality || {};
      tr.appendChild(cell(q.status === 'ok' ? '正常' : ((q.warning_codes || []).join(' / ') || '—')));
      const stTd = document.createElement('td');
      const sel = document.createElement('select');
      [['pending', '待复核'], ['verified', '已复核'], ['flagged', '存疑']].forEach(pair => {
        const o = document.createElement('option'); o.value = pair[0]; o.textContent = pair[1]; sel.appendChild(o);
      });
      sel.value = item.review_status;
      stTd.appendChild(sel); tr.appendChild(stTd);
      const noteTd = document.createElement('td');
      const inp = document.createElement('input');
      inp.className = 'note'; inp.maxLength = 200; inp.value = item.review_note || ''; inp.placeholder = '可选备注';
      noteTd.appendChild(inp); tr.appendChild(noteTd);
      const actTd = document.createElement('td');
      const saveBtn = document.createElement('button');
      saveBtn.className = 'small'; saveBtn.type = 'button'; saveBtn.textContent = '保存';
      saveBtn.addEventListener('click', async () => {
        saveBtn.disabled = true;
        try {
          const r = await fetch('/api/reviews/' + encodeURIComponent(item.review_id) + '/status', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ status: sel.value, note: inp.value })
          });
          const d = await r.json();
          if (!r.ok) throw new Error(d.message || ('HTTP ' + r.status));
          await loadReviews();
        } catch (e) {
          statusEl.textContent = '保存复核状态失败：' + e.message;
        } finally {
          saveBtn.disabled = false;
        }
      });
      actTd.appendChild(saveBtn); tr.appendChild(actTd);
      reviewBody.appendChild(tr);
    });
  } catch (err) {
    queueSummary.textContent = '加载失败：' + err.message;
  }
}
refreshBtn.addEventListener('click', loadReviews);
filterBtn.addEventListener('click', loadReviews);
filterReset.addEventListener('click', () => {
  filterStatus.value = ''; filterTrack.value = ''; filterQ.value = '';
  loadReviews();
});
filterQ.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') loadReviews(); });
exportCsvBtn.addEventListener('click', () => {
  const qs = reviewQuery();
  window.location.href = '/api/reviews/export.csv' + (qs ? '?' + qs : '');
});
reviewImportBtn.addEventListener('click', () => reviewImportFile.click());
reviewImportFile.addEventListener('change', async () => {
  const file = reviewImportFile.files && reviewImportFile.files[0];
  if (!file) return;
  reviewImportStatus.textContent = '导入中…';
  try {
    let payload;
    try { payload = JSON.parse(await file.text()); }
    catch (e) { throw new Error('不是合法 JSON'); }
    const res = await fetch('/api/reviews/import', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || ('HTTP ' + res.status));
    reviewImportStatus.textContent = '导入完成：匹配 ' + data.applied + ' 条（变更 ' + data.changed +
      '，未知 ' + data.skipped_unknown + '，无效 ' + data.skipped_invalid + '）';
    await loadReviews();
  } catch (err) {
    reviewImportStatus.textContent = '导入失败：' + err.message;
  } finally {
    reviewImportFile.value = '';
  }
});
exportBtn.addEventListener('click', async () => {
  exportBtn.disabled = true;
  try {
    const res = await fetch('/api/reviews/export');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = 'service_review_export.json';
    document.body.appendChild(a); a.click(); a.remove();
    URL.revokeObjectURL(url);
  } catch (err) {
    statusEl.textContent = '导出失败：' + err.message;
  } finally {
    exportBtn.disabled = false;
  }
});
batchBtn.addEventListener('click', async () => {
  const file = zipEl.files && zipEl.files[0];
  if (!file) { batchStatus.textContent = '请先选择 ZIP 压缩包'; return; }
  batchBtn.disabled = true; batchStatus.textContent = '批量推理中…'; batchJson.style.display = 'none';
  try {
    const res = await fetch('/api/inspect_batch?conf=' + encodeURIComponent(confEl.value || '0.35'), {
      method: 'POST', headers: { 'Content-Type': 'application/zip' }, body: file
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || ('HTTP ' + res.status));
    const t = data.totals;
    batchStatus.textContent = '完成：处理 ' + t.processed + ' / ' + t.images + '，失败 ' + t.failed +
      '，缺陷图 ' + t.with_defect + '，严重 ' + t.critical + '，正常 ' + t.normal;
    batchJson.textContent = JSON.stringify(data, null, 2);
    batchJson.style.display = 'block';
    await loadReviews();
  } catch (err) {
    batchStatus.textContent = '失败：' + err.message;
  } finally {
    batchBtn.disabled = false;
  }
});
loadReviews();
</script>
</body>
</html>
"""


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = int(status)
        self.code = code
        self.message = message


class InspectionService:
    """把字节流解码 → 预测 → 规则分级 → 标注编码，线程内串行调用模型。"""

    def __init__(
        self,
        predict_fn: Callable[[Any, float, float], tuple[list[dict[str, Any]], dict[str, Any]]],
        *,
        weights_name: str = "",
        default_conf: float = 0.35,
        critical_conf: float = 0.50,
        iou: float = 0.7,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
        ledger: ReviewLedger | None = None,
        max_batch_upload_bytes: int = MAX_BATCH_UPLOAD_BYTES,
        max_batch_images: int = MAX_BATCH_IMAGES,
        max_batch_uncompressed_bytes: int = MAX_BATCH_UNCOMPRESSED_BYTES,
    ):
        self.predict_fn = predict_fn
        self.weights_name = weights_name
        self.default_conf = float(default_conf)
        self.critical_conf = float(critical_conf)
        self.iou = float(iou)
        self.max_upload_bytes = int(max_upload_bytes)
        self.ledger = ledger if ledger is not None else ReviewLedger()
        self.max_batch_upload_bytes = int(max_batch_upload_bytes)
        self.max_batch_images = int(max_batch_images)
        self.max_batch_uncompressed_bytes = int(max_batch_uncompressed_bytes)
        self._lock = threading.Lock()

    def resolve_thresholds(
        self, conf: float | None, critical_conf: float | None,
    ) -> tuple[float, float]:
        try:
            conf = self.default_conf if conf is None else float(conf)
            critical_conf = self.critical_conf if critical_conf is None else float(critical_conf)
        except (TypeError, ValueError):
            raise ServiceError(400, "invalid_query", "conf / critical_conf 需要数字")
        if not (0.0 < conf <= 1.0):
            raise ServiceError(400, "invalid_conf", "conf 必须在 (0, 1] 内")
        if not (conf <= critical_conf <= 1.0):
            raise ServiceError(400, "invalid_critical_conf", "critical_conf 必须在 [conf, 1] 内")
        return conf, critical_conf

    def inspect(
        self,
        image_bytes: bytes,
        *,
        conf: float | None = None,
        critical_conf: float | None = None,
        image_name: str | None = None,
    ) -> dict[str, Any]:
        if not image_bytes:
            raise ServiceError(400, "empty_image", "请求体为空，需要 JPEG/PNG 图片字节")
        if len(image_bytes) > self.max_upload_bytes:
            raise ServiceError(
                413, "payload_too_large",
                f"图片超过上限 {self.max_upload_bytes} 字节",
            )
        conf, critical_conf = self.resolve_thresholds(conf, critical_conf)

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ServiceError(400, "invalid_image", "无法解码图片，需为 JPEG/PNG 等常见格式")
        h, w = img.shape[:2]
        with self._lock:
            dets, meta = self.predict_fn(img, conf, self.iou)
        ev = evaluate_defect_detections(dets, w, h, min_conf=conf, critical_conf=critical_conf)
        annotated = annotate_insulator_image(img.copy(), ev)
        ok, encoded = cv2.imencode(
            ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90],
        )
        if not ok:
            raise ServiceError(500, "encode_failed", "标注图编码失败")
        b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        quality = assess_image_quality(img)
        result = {
            "project": "powerline-uav-inspection",
            "task": "绝缘子缺陷检测（本地 HTTP 服务）",
            "model": {**meta, "weights": meta.get("weights") or self.weights_name},
            "image_size": [w, h],
            "image_name": sanitize_image_name(image_name),
            "operating_point": {"conf": conf, "critical_conf": critical_conf},
            "image_quality": quality,
            "summary": ev["summary"],
            "defect_events": ev["defect_events"],
            "insulator_events": ev["insulator_events"],
            "annotated_image_b64": b64,
            "human_review_required": True,
            "scope_note": (
                "仅在 CPLID 公开数据集微调权重上做本地演示，缺陷部分含合成图像，"
                "验证集仅 170 张，不能代表现场泛化精度，所有结果均需人工复核。"
            ),
        }
        item = self.ledger.record(result, image_name=image_name)
        result["review_id"] = item["review_id"]
        return result

    def inspect_batch_zip(
        self,
        zip_bytes: bytes,
        *,
        conf: float | None = None,
        critical_conf: float | None = None,
        include_annotated: bool = False,
    ) -> dict[str, Any]:
        """在内存中解压 ZIP，对其中图片逐张调用 inspect；单张失败不中断整批。"""
        conf, critical_conf = self.resolve_thresholds(conf, critical_conf)
        if not zip_bytes:
            raise ServiceError(400, "empty_zip", "请求体为空，需要 ZIP 压缩包")
        if len(zip_bytes) > self.max_batch_upload_bytes:
            raise ServiceError(
                413, "payload_too_large",
                f"ZIP 超过上限 {self.max_batch_upload_bytes} 字节",
            )
        try:
            zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        except zipfile.BadZipFile:
            raise ServiceError(400, "invalid_zip", "无法解析 ZIP 压缩包")
        with zf:
            entries: list[tuple[str, zipfile.ZipInfo]] = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                parts = info.filename.replace("\\", "/").split("/")
                if "__MACOSX" in parts:
                    continue
                name = sanitize_image_name(info.filename)
                if not name or name.startswith("."):
                    continue
                if not name.lower().endswith(BATCH_IMAGE_EXTS):
                    continue
                entries.append((name, info))
            if not entries:
                raise ServiceError(400, "empty_zip", "ZIP 中没有 JPEG/PNG/BMP/WEBP 图片")
            if len(entries) > self.max_batch_images:
                raise ServiceError(
                    413, "too_many_images",
                    f"图片数量 {len(entries)} 超过上限 {self.max_batch_images}",
                )
            declared = sum(max(0, int(info.file_size)) for _, info in entries)
            if declared > self.max_batch_uncompressed_bytes:
                raise ServiceError(
                    413, "zip_too_large",
                    f"解压后总大小超过上限 {self.max_batch_uncompressed_bytes} 字节",
                )
            entries.sort(key=lambda pair: pair[1].filename)

            items: list[dict[str, Any]] = []
            total_read = 0
            annotated_count = 0
            out_buf = io.BytesIO()
            out_zf = (
                zipfile.ZipFile(out_buf, "w", zipfile.ZIP_STORED)
                if include_annotated else None
            )
            try:
                for name, info in entries:
                    entry: dict[str, Any] = {"image": name}
                    if int(info.file_size) > self.max_upload_bytes:
                        items.append({
                            **entry, "ok": False, "error": "payload_too_large",
                            "message": f"单张图片超过上限 {self.max_upload_bytes} 字节",
                        })
                        continue
                    try:
                        with zf.open(info, "r") as fh:
                            data = fh.read(self.max_upload_bytes + 1)
                    except Exception:
                        items.append({
                            **entry, "ok": False, "error": "invalid_zip",
                            "message": "读取 ZIP 条目失败",
                        })
                        continue
                    total_read += len(data)
                    if total_read > self.max_batch_uncompressed_bytes:
                        raise ServiceError(
                            413, "zip_too_large",
                            f"解压后读取总量超过上限 {self.max_batch_uncompressed_bytes} 字节",
                        )
                    if len(data) > self.max_upload_bytes:
                        items.append({
                            **entry, "ok": False, "error": "payload_too_large",
                            "message": f"单张图片超过上限 {self.max_upload_bytes} 字节",
                        })
                        continue
                    try:
                        result = self.inspect(
                            data, conf=conf, critical_conf=critical_conf, image_name=name,
                        )
                    except ServiceError as err:
                        items.append({
                            **entry, "ok": False, "error": err.code, "message": err.message,
                        })
                        continue
                    items.append({
                        **entry,
                        "ok": True,
                        "review_id": result["review_id"],
                        "summary": result["summary"],
                        "image_size": result["image_size"],
                        "image_quality": result["image_quality"],
                        "operating_point": result["operating_point"],
                    })
                    if out_zf is not None:
                        stem = name.rsplit(".", 1)[0]
                        out_zf.writestr(
                            f"{stem}_annotated.jpg",
                            base64.b64decode(result["annotated_image_b64"]),
                        )
                        annotated_count += 1
            finally:
                if out_zf is not None:
                    out_zf.close()

        ok_items = [x for x in items if x["ok"]]
        totals = {
            "images": len(items),
            "processed": len(ok_items),
            "failed": len(items) - len(ok_items),
            "with_defect": sum(1 for x in ok_items if x["summary"]["defect_count"] > 0),
            "critical": sum(1 for x in ok_items if x["summary"]["critical_count"] > 0),
            "normal": sum(1 for x in ok_items if x["summary"]["defect_count"] == 0),
            "annotated_files": annotated_count,
        }
        payload: dict[str, Any] = {
            "project": "powerline-uav-inspection",
            "task": "绝缘子缺陷检测（本地 HTTP ZIP 批量）",
            "weights": self.weights_name,
            "operating_point": {"conf": conf, "critical_conf": critical_conf},
            "totals": totals,
            "items": items,
            "human_review_required": True,
            "scope_note": (
                "ZIP 仅在本机内存中解压，不落盘；最多 50 张图片、ZIP 32 MB、解压总量 128 MB、"
                "单张 8 MB。仅在 CPLID 公开数据集微调权重上做本地演示，不能代表现场泛化精度，"
                "所有结果均需人工复核。"
            ),
        }
        if include_annotated:
            payload["annotated_zip_b64"] = base64.b64encode(out_buf.getvalue()).decode("ascii")
        return payload


def _query_float(query: dict[str, list[str]], key: str) -> float | None:
    raw = query.get(key)
    if not raw:
        return None
    try:
        return float(raw[0])
    except (TypeError, ValueError):
        raise ServiceError(400, "invalid_query", f"查询参数 {key} 需要数字")


def _parse_review_query(query: dict[str, list[str]]) -> tuple[str | None, str | None, str | None, int | None, int]:
    """解析 /api/reviews 与 export.csv 的筛选/分页查询参数。"""
    status = (query.get("status", [""])[0] or "").strip() or None
    if status is not None and status not in VALID_STATUSES:
        raise ServiceError(400, "invalid_review_status", "status 参数必须为 pending / verified / flagged")
    track = (query.get("track", [""])[0] or "").strip() or None
    if track is not None and track not in ("insulator", "corridor"):
        raise ServiceError(400, "invalid_query", "track 参数必须为 insulator / corridor")
    q = (query.get("q", [""])[0] or "").strip() or None
    if q is not None and len(q) > MAX_QUERY_LEN:
        raise ServiceError(400, "invalid_query", f"q 最长 {MAX_QUERY_LEN} 字符")
    limit_raw = (query.get("limit", [""])[0] or "").strip()
    limit: int | None = None
    if limit_raw:
        try:
            limit = int(limit_raw)
        except ValueError:
            raise ServiceError(400, "invalid_query", "limit 需要整数")
        if not (1 <= limit <= 200):
            raise ServiceError(400, "invalid_query", "limit 必须在 1..200 内")
    offset_raw = (query.get("offset", [""])[0] or "").strip()
    offset = 0
    if offset_raw:
        try:
            offset = int(offset_raw)
        except ValueError:
            raise ServiceError(400, "invalid_query", "offset 需要整数")
        if offset < 0:
            raise ServiceError(400, "invalid_query", "offset 必须为非负整数")
    return status, track, q, limit, offset


def create_server(
    host: str,
    port: int,
    service: InspectionService,
    corridor_service: Any = None,
) -> ThreadingHTTPServer:
    """创建可测试的本地 HTTP 服务（create_server 后调用 serve_forever）。

    corridor_service 可选：传入 CorridorInspectionService 时启用轨道 A 页面与接口，
    并与 service 共用同一复核台账。
    """
    from .corridor_service import CORRIDOR_PAGE_HTML, MAX_CORRIDOR_JSON_BYTES

    class Handler(BaseHTTPRequestHandler):
        server_version = "PowerlineInspect/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: N802
            return

        def _send(
            self, status: int, data: bytes, content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            self._send(
                status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def _error(self, err: ServiceError) -> None:
            self._json(err.status, {"error": err.code, "message": err.message})

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/":
                page = PAGE_HTML
                link = (
                    ' · <a href="/corridor" style="color:#58c4ff">轨道 A 走廊检测页 →</a>'
                    if corridor_service is not None else ""
                )
                page = page.replace("<!--CORRIDOR_LINK-->", link)
                self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/corridor":
                if corridor_service is None:
                    self._json(503, {"error": "track_disabled", "message": "未配置轨道 A 权重"})
                else:
                    self._send(200, CORRIDOR_PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/health":
                endpoints = {
                    "upload_page": "/",
                    "inspect": "POST /api/inspect",
                    "inspect_batch": "POST /api/inspect_batch",
                    "reviews": "GET /api/reviews",
                    "review_status": "POST /api/reviews/{id}/status",
                    "review_import": "POST /api/reviews/import",
                    "review_export": "GET /api/reviews/export",
                    "review_export_csv": "GET /api/reviews/export.csv",
                    "health": "GET /health",
                }
                health: dict[str, Any] = {
                    "status": "ok",
                    "service": "powerline-inspection-service",
                    "weights": service.weights_name,
                    "max_upload_bytes": service.max_upload_bytes,
                    "max_batch_upload_bytes": service.max_batch_upload_bytes,
                    "max_batch_images": service.max_batch_images,
                    "corridor_enabled": corridor_service is not None,
                    "review_items": len(service.ledger.list_items()),
                }
                if corridor_service is not None:
                    health["corridor_weights"] = corridor_service.weights_name
                    endpoints["corridor_page"] = "/corridor"
                    endpoints["corridor_inspect"] = "POST /api/corridor/inspect"
                    endpoints["corridor_inspect_batch"] = "POST /api/corridor/inspect_batch"
                health["endpoints"] = endpoints
                self._json(200, health)
            elif path == "/api/reviews":
                try:
                    status, track, q, limit, offset = _parse_review_query(parse_qs(parsed.query))
                    selection = service.ledger.select_items(
                        status=status, track=track, q=q, limit=limit, offset=offset,
                    )
                except ServiceError as err:
                    self._error(err)
                    return
                except ValueError as err:
                    self._error(ServiceError(400, "invalid_query", str(err)))
                    return
                self._json(200, {
                    "items": selection["items"],
                    "totals": service.ledger.totals(),
                    "selection": {k: v for k, v in selection.items() if k != "items"},
                })
            elif path == "/api/reviews/export.csv":
                try:
                    status, track, q, _, _ = _parse_review_query(parse_qs(parsed.query))
                    csv_text = service.ledger.export_csv(status=status, track=track, q=q)
                except ServiceError as err:
                    self._error(err)
                    return
                except ValueError as err:
                    self._error(ServiceError(400, "invalid_query", str(err)))
                    return
                self._send(
                    200, csv_text.encode("utf-8"), "text/csv; charset=utf-8",
                    {"Content-Disposition": 'attachment; filename="service_reviews.csv"'},
                )
            elif path == "/api/reviews/export":
                tracks = None
                if corridor_service is not None:
                    tracks = {
                        "insulator": service.weights_name,
                        "corridor": corridor_service.weights_name,
                    }
                payload = service.ledger.export(weights=service.weights_name, tracks=tracks)
                data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
                self._send(
                    200, data, "application/json; charset=utf-8",
                    {"Content-Disposition": 'attachment; filename="service_review_export.json"'},
                )
            else:
                self._json(404, {"error": "not_found", "message": f"未知路径: {path}"})

        def _handle_review_status(self, review_id: str) -> None:
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                raise ServiceError(415, "unsupported_media_type", "请发送 application/json")
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ServiceError(411, "length_required", "缺少 Content-Length")
            try:
                length = int(raw_len)
            except ValueError:
                raise ServiceError(400, "invalid_length", "Content-Length 非法")
            if length < 0:
                raise ServiceError(400, "invalid_length", "Content-Length 非法")
            if length > 8192:
                raise ServiceError(413, "payload_too_large", "复核请求超过上限 8192 字节")
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                raise ServiceError(400, "invalid_json", "请求体不是合法 JSON")
            if not isinstance(payload, dict):
                raise ServiceError(400, "invalid_json", "请求体需要 JSON 对象")
            if "status" not in payload:
                raise ServiceError(400, "invalid_review_status", "缺少 status")
            try:
                item = service.ledger.update(
                    review_id, status=payload.get("status"), note=payload.get("note"),
                )
            except ValueError as err:
                code = "invalid_review_status" if "status" in str(err) else "invalid_note"
                raise ServiceError(400, code, str(err))
            except KeyError:
                raise ServiceError(404, "review_not_found", f"未知复核条目: {review_id}")
            self._json(200, item)

        def _handle_review_import(self) -> None:
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                raise ServiceError(415, "unsupported_media_type", "请发送 application/json")
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ServiceError(411, "length_required", "缺少 Content-Length")
            try:
                length = int(raw_len)
            except ValueError:
                raise ServiceError(400, "invalid_length", "Content-Length 非法")
            if length < 0:
                raise ServiceError(400, "invalid_length", "Content-Length 非法")
            if length > 262144:
                raise ServiceError(413, "payload_too_large", "复核导入请求超过上限 262144 字节")
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                raise ServiceError(400, "invalid_json", "请求体不是合法 JSON")
            try:
                result = service.ledger.apply_review_state(payload)
            except ValueError as err:
                raise ServiceError(400, "invalid_review_import", str(err))
            self._json(200, result)

        def _handle_corridor_inspect(self, parsed: Any) -> None:
            if corridor_service is None:
                raise ServiceError(503, "track_disabled", "未配置轨道 A 权重")
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                raise ServiceError(415, "unsupported_media_type", "请发送 application/json")
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ServiceError(411, "length_required", "缺少 Content-Length")
            try:
                length = int(raw_len)
            except ValueError:
                raise ServiceError(400, "invalid_length", "Content-Length 非法")
            if length < 0:
                raise ServiceError(400, "invalid_length", "Content-Length 非法")
            if length > MAX_CORRIDOR_JSON_BYTES:
                raise ServiceError(
                    413, "payload_too_large",
                    f"JSON 请求体超过上限 {MAX_CORRIDOR_JSON_BYTES} 字节",
                )
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                raise ServiceError(400, "invalid_json", "请求体不是合法 JSON")
            query = parse_qs(parsed.query)
            name = query.get("name", [""])[0] or None
            result = corridor_service.inspect_payload(payload, name=name)
            self._json(200, result)

        def _handle_corridor_batch(self, parsed: Any) -> None:
            if corridor_service is None:
                raise ServiceError(503, "track_disabled", "未配置轨道 A 权重")
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype not in ("application/zip", "application/x-zip-compressed", "application/octet-stream"):
                raise ServiceError(415, "unsupported_media_type", "请发送 application/zip 或 application/octet-stream")
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ServiceError(411, "length_required", "缺少 Content-Length")
            try:
                length = int(raw_len)
            except ValueError:
                raise ServiceError(400, "invalid_length", "Content-Length 非法")
            if length < 0:
                raise ServiceError(400, "invalid_length", "Content-Length 非法")
            if length > corridor_service.max_batch_upload_bytes:
                raise ServiceError(
                    413, "payload_too_large",
                    f"ZIP 超过上限 {corridor_service.max_batch_upload_bytes} 字节",
                )
            query = parse_qs(parsed.query)
            raw_poly = query.get("corridor_polygon", [None])[0]
            polygon = None
            if raw_poly is not None:
                try:
                    polygon = json.loads(raw_poly)
                except Exception:
                    raise ServiceError(400, "invalid_corridor", "corridor_polygon 需要 JSON 数组")
            conf = _query_float(query, "conf")
            gsd = _query_float(query, "gsd_cm_per_px")
            buffer_m = _query_float(query, "buffer_m")
            buffer_ratio = _query_float(query, "buffer_ratio")
            include_annotated = query.get("include_annotated", ["0"])[0].strip().lower() in ("1", "true", "yes")
            data = self.rfile.read(length)
            result = corridor_service.inspect_batch_zip(
                data,
                corridor_polygon=polygon,
                gsd_cm_per_px=gsd,
                buffer_m=buffer_m,
                buffer_ratio=buffer_ratio,
                conf=conf,
                include_annotated=include_annotated,
            )
            self._json(200, result)

        def _handle_inspect_batch(self, parsed: Any) -> None:
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype not in ("application/zip", "application/x-zip-compressed", "application/octet-stream"):
                raise ServiceError(415, "unsupported_media_type", "请发送 application/zip 或 application/octet-stream")
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ServiceError(411, "length_required", "缺少 Content-Length")
            try:
                length = int(raw_len)
            except ValueError:
                raise ServiceError(400, "invalid_length", "Content-Length 非法")
            if length < 0:
                raise ServiceError(400, "invalid_length", "Content-Length 非法")
            if length > service.max_batch_upload_bytes:
                raise ServiceError(
                    413, "payload_too_large",
                    f"ZIP 超过上限 {service.max_batch_upload_bytes} 字节",
                )
            data = self.rfile.read(length)
            query = parse_qs(parsed.query)
            conf = _query_float(query, "conf")
            critical_conf = _query_float(query, "critical_conf")
            include_annotated = query.get("include_annotated", ["0"])[0].strip().lower() in ("1", "true", "yes")
            result = service.inspect_batch_zip(
                data, conf=conf, critical_conf=critical_conf,
                include_annotated=include_annotated,
            )
            self._json(200, result)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/api/corridor/inspect_batch":
                try:
                    self._handle_corridor_batch(parsed)
                except ServiceError as err:
                    self._error(err)
                except OSError:
                    traceback.print_exc()
                    self._error(ServiceError(500, "ledger_write_failed", "复核台账写入失败"))
                except Exception:
                    traceback.print_exc()
                    self._error(ServiceError(500, "batch_failed", "批量推理过程发生内部错误"))
                return
            if parsed.path == "/api/corridor/inspect":
                try:
                    self._handle_corridor_inspect(parsed)
                except ServiceError as err:
                    self._error(err)
                except OSError:
                    traceback.print_exc()
                    self._error(ServiceError(500, "ledger_write_failed", "复核台账写入失败"))
                except Exception:
                    traceback.print_exc()
                    self._error(ServiceError(500, "inference_failed", "推理过程发生内部错误"))
                return
            if parsed.path in ("/api/inspect_batch", "/inspect_batch"):
                try:
                    self._handle_inspect_batch(parsed)
                except ServiceError as err:
                    self._error(err)
                except OSError:
                    traceback.print_exc()
                    self._error(ServiceError(500, "ledger_write_failed", "复核台账写入失败"))
                except Exception:
                    traceback.print_exc()
                    self._error(ServiceError(500, "batch_failed", "批量推理过程发生内部错误"))
                return
            if parsed.path == "/api/reviews/import":
                try:
                    self._handle_review_import()
                except ServiceError as err:
                    self._error(err)
                except OSError:
                    traceback.print_exc()
                    self._error(ServiceError(500, "ledger_write_failed", "复核台账写入失败"))
                return
            if parsed.path not in ("/api/inspect", "/inspect"):
                match = re.fullmatch(r"/api/reviews/([^/]+)/status", parsed.path)
                if match:
                    try:
                        self._handle_review_status(unquote(match.group(1)))
                    except ServiceError as err:
                        self._error(err)
                    except OSError:
                        traceback.print_exc()
                        self._error(ServiceError(500, "ledger_write_failed", "复核台账写入失败"))
                    return
                self._json(404, {"error": "not_found", "message": f"未知路径: {parsed.path}"})
                return
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                self._error(ServiceError(411, "length_required", "缺少 Content-Length"))
                return
            try:
                length = int(raw_len)
            except ValueError:
                self._error(ServiceError(400, "invalid_length", "Content-Length 非法"))
                return
            if length < 0:
                self._error(ServiceError(400, "invalid_length", "Content-Length 非法"))
                return
            if length > service.max_upload_bytes:
                self._error(ServiceError(
                    413, "payload_too_large",
                    f"图片超过上限 {service.max_upload_bytes} 字节",
                ))
                return
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype and ctype not in ("application/octet-stream",) and not ctype.startswith("image/"):
                self._error(ServiceError(415, "unsupported_media_type", "请发送 image/* 或 application/octet-stream"))
                return
            data = self.rfile.read(length)
            try:
                query = parse_qs(parsed.query)
                conf = _query_float(query, "conf")
                critical_conf = _query_float(query, "critical_conf")
                image_name = query.get("name", [""])[0]
                result = service.inspect(
                    data, conf=conf, critical_conf=critical_conf, image_name=image_name,
                )
            except ServiceError as err:
                self._error(err)
                return
            except OSError:
                traceback.print_exc()
                self._error(ServiceError(500, "ledger_write_failed", "复核台账写入失败"))
                return
            except Exception:
                traceback.print_exc()
                self._error(ServiceError(500, "inference_failed", "推理过程发生内部错误"))
                return
            self._json(200, result)

    return ThreadingHTTPServer((host, port), Handler)