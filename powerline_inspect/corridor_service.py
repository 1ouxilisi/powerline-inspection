"""轨道 A（走廊外部隐患代理）本地 HTTP 服务核心：JSON + Base64 单图接口。

复用确定性走廊规则（powerline_inspect.rules）与现有标注样式，不引入新模型。
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import math
import threading
import zipfile
from typing import Any, Callable

import cv2
import numpy as np

from .inference import LEVEL_COLORS
from .quality import assess_image_quality
from .review_ledger import ReviewLedger, sanitize_image_name
from .rules import evaluate_detections, summarize_events
from .service import (
    BATCH_IMAGE_EXTS,
    MAX_BATCH_IMAGES,
    MAX_BATCH_UNCOMPRESSED_BYTES,
    MAX_BATCH_UPLOAD_BYTES,
    MAX_UPLOAD_BYTES,
    ServiceError,
)

MAX_CORRIDOR_JSON_BYTES = 12 * 1024 * 1024
MAX_POLYGON_POINTS = 64

CORRIDOR_PAGE_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>走廊外部隐患 · 本地推理服务</title>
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
  a { color:var(--info); }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:12px;
    padding:16px; margin-bottom:16px; }
  .row { display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
  input[type=number], input[type=text] { width:86px; padding:6px 8px; border-radius:8px;
    border:1px solid var(--line); background:#0a171d; color:var(--text); }
  textarea { width:100%; margin-top:10px; padding:8px; border-radius:8px; border:1px solid var(--line);
    background:#0a171d; color:var(--text); font-size:12px; font-family:ui-monospace,Menlo,Consolas,monospace; }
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
    color:#cfe8ee; max-height:300px; overflow:auto; margin:0; }
  footer { color:var(--muted); font-size:11px; line-height:1.7; margin-top:16px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="kicker">TRACK A · CORRIDOR HAZARD · LOCAL HTTP SERVICE</div>
    <h1>走廊外部隐患 · 本地上传演示</h1>
    <p class="sub">复用 VisDrone 交通目标检测器做线路走廊外部隐患代理：检测进入走廊多边形的车辆/行人/非机动车并分级。不是电力设备缺陷检测，所有结果均需人工复核。<a href="/">返回绝缘子检测页 →</a></p>
  </header>

  <div class="panel">
    <div class="row">
      <input id="file" type="file" accept="image/*">
      <label>conf <input id="conf" type="number" min="0.05" max="0.95" step="0.05" value="0.25"></label>
      <label>GSD cm/px <input id="gsd" type="text" placeholder="可选"></label>
      <label>buffer_m <input id="buf" type="number" min="0.1" step="0.5" value="8.0"></label>
      <button id="go" type="button">开始检测</button>
      <span id="status" class="status">等待选择图片</span>
    </div>
    <textarea id="poly" rows="3" spellcheck="false">[[0.37, 0.0], [0.54, 0.0], [0.61, 0.55], [0.58, 1.0], [0.27, 1.0], [0.42, 0.55]]</textarea>
    <p class="sub">corridor_polygon：归一化 [x,y] 点（0..1），默认值来自 corridor.example.json。GSD 留空时使用归一化像素比例缓冲区（无米制距离）；填入 GSD 后按 buffer_m 计算近似米制缓冲，仍为调用方假设值，未做现场标定。</p>
    <div class="row" style="margin-top:14px; border-top:1px solid var(--line); padding-top:12px;">
      <input id="zipfile" type="file" accept=".zip,application/zip">
      <button id="gozip" type="button">ZIP 批量检测</button>
      <span id="bstatus" class="status">批量：等待选择 ZIP（最多 50 张 / 32 MB，共用上方多边形与 GSD/buffer 参数）</span>
    </div>
    <div id="bpanel" style="display:none; margin-top:12px;">
      <div id="bmetrics"></div>
      <div id="bitems" style="margin-top:10px; font-size:12px; line-height:1.9;"></div>
      <a id="bdownload" style="display:none; font-size:13px; margin-top:8px;">下载标注图 ZIP</a>
    </div>
  </div>

  <div class="grid" id="result-grid" style="display:none">
    <div class="panel">
      <img id="preview" alt="走廊隐患标注结果">
    </div>
    <div class="panel">
      <div id="metrics"></div>
      <pre id="json" style="margin-top:12px"></pre>
    </div>
  </div>

  <footer>接口：POST /api/corridor/inspect（JSON：image_b64 + corridor_polygon，可选 gsd_cm_per_px / buffer_m / buffer_ratio / conf / name）· POST /api/corridor/inspect_batch（原始 ZIP + 查询参数 corridor_polygon 等）· 复核台账与绝缘子页共享：GET /api/reviews、POST /api/reviews/{id}/status、GET /api/reviews/export · 健康检查：GET /health。<br>
  边界：模型在 VisDrone 交通目标上训练，不检测绝缘子、金具、鸟巢、导线断股；GSD/缓冲区未标定；服务无鉴权/HTTPS/队列，仅本机演示。</footer>
</div>
<script>
const fileEl = document.getElementById('file');
const confEl = document.getElementById('conf');
const gsdEl = document.getElementById('gsd');
const bufEl = document.getElementById('buf');
const polyEl = document.getElementById('poly');
const btn = document.getElementById('go');
const statusEl = document.getElementById('status');
const preview = document.getElementById('preview');
const metrics = document.getElementById('metrics');
const jsonEl = document.getElementById('json');
const resultGrid = document.getElementById('result-grid');
const zipEl = document.getElementById('zipfile');
const btnZip = document.getElementById('gozip');
const bstatus = document.getElementById('bstatus');
const bpanel = document.getElementById('bpanel');
const bmetrics = document.getElementById('bmetrics');
const bitems = document.getElementById('bitems');
const bdownload = document.getElementById('bdownload');
let lastBlobUrl = null;

function metric(label, value, cls) {
  const row = document.createElement('div');
  row.className = 'metric';
  const l = document.createElement('span'); l.textContent = label;
  const v = document.createElement('b'); v.textContent = value; if (cls) v.className = cls;
  row.appendChild(l); row.appendChild(v); return row;
}
function readBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const s = String(reader.result || '');
      resolve(s.includes(',') ? s.split(',').slice(1).join(',') : s);
    };
    reader.onerror = () => reject(new Error('读取文件失败'));
    reader.readAsDataURL(file);
  });
}
btn.addEventListener('click', async () => {
  const file = fileEl.files && fileEl.files[0];
  if (!file) { statusEl.textContent = '请先选择一张图片'; return; }
  let poly;
  try { poly = JSON.parse(polyEl.value); } catch (e) { statusEl.textContent = '走廊多边形不是合法 JSON'; return; }
  const gsdText = (gsdEl.value || '').trim();
  btn.disabled = true; statusEl.textContent = '推理中…';
  metrics.innerHTML = ''; jsonEl.textContent = ''; resultGrid.style.display = 'none';
  try {
    const b64 = await readBase64(file);
    const payload = {
      image_b64: b64, corridor_polygon: poly, conf: Number(confEl.value || '0.25'),
      buffer_m: Number(bufEl.value || '8.0'), name: file.name || ''
    };
    if (gsdText) payload.gsd_cm_per_px = Number(gsdText);
    const res = await fetch('/api/corridor/inspect', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || ('HTTP ' + res.status));
    preview.src = 'data:image/jpeg;base64,' + data.annotated_image_b64;
    preview.style.display = 'block';
    resultGrid.style.display = 'grid';
    const s = data.summary;
    metrics.appendChild(metric('事件总数', String(s.total), s.total > 0 ? 'crit' : 'ok'));
    metrics.appendChild(metric('严重 / 关注 / 提示', s.counts.critical + ' / ' + s.counts.warn + ' / ' + s.counts.info));
    metrics.appendChild(metric('最大等级', s.max_level, s.max_level === 'critical' ? 'crit' : (s.max_level === 'warn' ? 'warn' : 'ok')));
    metrics.appendChild(metric('缓冲模式', data.corridor.mode === 'metric_gsd' ? 'GSD 米制（假设）' : '归一化代理'));
    metrics.appendChild(metric('图像质量', data.image_quality.status === 'ok' ? '正常' : data.image_quality.warning_codes.join(' / '), data.image_quality.status === 'ok' ? 'ok' : 'warn'));
    metrics.appendChild(metric('人工复核', '必需', 'warn'));
    const clean = Object.assign({}, data); delete clean.annotated_image_b64;
    jsonEl.textContent = JSON.stringify(clean, null, 2);
    statusEl.textContent = '完成 · 已登记 ' + data.review_id;
  } catch (err) {
    statusEl.textContent = '失败：' + err.message;
  } finally {
    btn.disabled = false;
  }
});
btnZip.addEventListener('click', async () => {
  const file = zipEl.files && zipEl.files[0];
  if (!file) { bstatus.textContent = '请先选择一个 ZIP 压缩包'; return; }
  let poly;
  try { poly = JSON.parse(polyEl.value); } catch (e) { bstatus.textContent = '走廊多边形不是合法 JSON'; return; }
  const gsdText = (gsdEl.value || '').trim();
  const qs = new URLSearchParams();
  qs.set('corridor_polygon', JSON.stringify(poly));
  qs.set('conf', confEl.value || '0.25');
  qs.set('buffer_m', bufEl.value || '8.0');
  if (gsdText) qs.set('gsd_cm_per_px', gsdText);
  qs.set('include_annotated', '1');
  btnZip.disabled = true; bstatus.textContent = '批量推理中…（逐张串行）';
  bpanel.style.display = 'none'; bmetrics.innerHTML = ''; bitems.innerHTML = '';
  try {
    const res = await fetch('/api/corridor/inspect_batch?' + qs.toString(), {
      method: 'POST', headers: { 'Content-Type': 'application/zip' }, body: file
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || ('HTTP ' + res.status));
    const t = data.totals;
    bpanel.style.display = 'block';
    bmetrics.appendChild(metric('图片总数', String(t.images)));
    bmetrics.appendChild(metric('已处理 / 失败', t.processed + ' / ' + t.failed, t.failed ? 'warn' : 'ok'));
    bmetrics.appendChild(metric('含目标 / 无目标', t.with_target + ' / ' + t.no_target));
    bmetrics.appendChild(metric('含严重图像', String(t.critical), t.critical ? 'crit' : 'ok'));
    bmetrics.appendChild(metric('事件 总数 / 严重 / 关注 / 提示', t.events + ' / ' + t.events_critical + ' / ' + t.events_warn + ' / ' + t.events_info));
    data.items.forEach(function(it) {
      const div = document.createElement('div');
      if (it.ok) {
        div.textContent = (it.summary.max_level === 'critical' ? '● ' : '○ ') + it.image + ' · 事件 ' + it.summary.total +
          '（' + it.summary.counts.critical + '/' + it.summary.counts.warn + '/' + it.summary.counts.info + '）· ' + it.review_id;
      } else {
        div.className = 'warn';
        div.textContent = '✕ ' + it.image + ' · ' + it.error;
      }
      bitems.appendChild(div);
    });
    if (data.annotated_zip_b64) {
      const bin = atob(data.annotated_zip_b64);
      const arr = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
      if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
      lastBlobUrl = URL.createObjectURL(new Blob([arr], { type: 'application/zip' }));
      bdownload.href = lastBlobUrl;
      bdownload.download = 'corridor_annotated.zip';
      bdownload.style.display = 'inline';
      bdownload.textContent = '下载标注图 ZIP（' + t.annotated_files + ' 个文件）';
    }
    bstatus.textContent = '完成：处理 ' + t.processed + ' / ' + t.images + '，失败 ' + t.failed + '，含目标 ' + t.with_target + '，含严重 ' + t.critical + '，事件 ' + t.events;
  } catch (err) {
    bpanel.style.display = 'block';
    bstatus.textContent = '批量失败：' + err.message;
  } finally {
    btnZip.disabled = false;
  }
});
</script>
</body>
</html>
"""


def _as_float(value: Any, name: str, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ServiceError(400, code, f"{name} 需要数字")
    out = float(value)
    if not math.isfinite(out):
        raise ServiceError(400, code, f"{name} 需要有限数字")
    return out


def validate_polygon(raw: Any) -> list[list[float]]:
    if not isinstance(raw, (list, tuple)) or len(raw) < 3:
        raise ServiceError(400, "invalid_corridor", "corridor_polygon 至少需要 3 个 [x,y] 点")
    if len(raw) > MAX_POLYGON_POINTS:
        raise ServiceError(400, "invalid_corridor", f"corridor_polygon 最多 {MAX_POLYGON_POINTS} 个点")
    pts: list[list[float]] = []
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ServiceError(400, "invalid_corridor", "corridor_polygon 每个点必须是 [x,y]")
        x = _as_float(point[0], "corridor_polygon x", "invalid_corridor")
        y = _as_float(point[1], "corridor_polygon y", "invalid_corridor")
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ServiceError(400, "invalid_corridor", "corridor_polygon 坐标必须在 0..1 内")
        pts.append([x, y])
    return pts


def annotate_corridor_image(
    img: Any, events: list[dict[str, Any]], polygon_norm: list[list[float]],
) -> Any:
    """在已解码 BGR 图像上绘制走廊多边形与分级框（返回新数组）。"""
    img = img.copy()
    h, w = img.shape[:2]
    overlay = img.copy()
    poly_px = np.array(
        [[int(round(float(x) * w)), int(round(float(y) * h))] for x, y in polygon_norm],
        dtype=np.int32,
    ).reshape(-1, 1, 2)
    cv2.fillPoly(overlay, [poly_px], (0, 200, 255))
    cv2.addWeighted(overlay, 0.14, img, 0.86, 0, img)
    cv2.polylines(img, [poly_px], True, (0, 200, 255), 2)
    for event in events:
        x1, y1, x2, y2 = [int(round(v)) for v in event["bbox_px"]]
        color = LEVEL_COLORS.get(event.get("level", ""), (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{event['class_name']} {float(event['risk_score']):.0f} {event['level']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = max(14, y1 - 5)
        cv2.rectangle(img, (x1, y_text - th - 4), (x1 + tw + 6, y_text + 2), color, -1)
        cv2.putText(
            img, label, (x1 + 3, y_text - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return img


class CorridorInspectionService:
    """轨道 A：图片字节 → 走廊规则分级 → 标注图 Base64 + 台账登记。"""

    def __init__(
        self,
        predict_fn: Callable[[Any, float, float], tuple[list[dict[str, Any]], dict[str, Any]]],
        *,
        weights_name: str = "",
        default_conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 960,
        default_buffer_ratio: float = 0.12,
        default_buffer_m: float = 10.0,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
        max_batch_upload_bytes: int = MAX_BATCH_UPLOAD_BYTES,
        max_batch_images: int = MAX_BATCH_IMAGES,
        max_batch_uncompressed_bytes: int = MAX_BATCH_UNCOMPRESSED_BYTES,
        ledger: ReviewLedger | None = None,
    ):
        self.predict_fn = predict_fn
        self.weights_name = weights_name
        self.default_conf = float(default_conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.default_buffer_ratio = float(default_buffer_ratio)
        self.default_buffer_m = float(default_buffer_m)
        self.max_upload_bytes = int(max_upload_bytes)
        self.max_batch_upload_bytes = int(max_batch_upload_bytes)
        self.max_batch_images = int(max_batch_images)
        self.max_batch_uncompressed_bytes = int(max_batch_uncompressed_bytes)
        self.ledger = ledger if ledger is not None else ReviewLedger()
        self._lock = threading.Lock()

    def _validate_params(
        self,
        corridor_polygon: Any,
        *,
        gsd_cm_per_px: Any = None,
        buffer_m: Any = None,
        buffer_ratio: Any = None,
        conf: Any = None,
    ) -> tuple[list[list[float]], float, float, float, float | None]:
        polygon = validate_polygon(corridor_polygon)
        conf = self.default_conf if conf is None else _as_float(conf, "conf", "invalid_conf")
        if not (0.0 < conf <= 1.0):
            raise ServiceError(400, "invalid_conf", "conf 必须在 (0, 1] 内")
        buffer_ratio = (
            self.default_buffer_ratio if buffer_ratio is None
            else _as_float(buffer_ratio, "buffer_ratio", "invalid_buffer")
        )
        buffer_m = (
            self.default_buffer_m if buffer_m is None
            else _as_float(buffer_m, "buffer_m", "invalid_buffer")
        )
        if buffer_ratio <= 0 or buffer_m <= 0:
            raise ServiceError(400, "invalid_buffer", "buffer_ratio / buffer_m 必须为正数")
        gsd = None if gsd_cm_per_px is None else _as_float(gsd_cm_per_px, "gsd_cm_per_px", "invalid_gsd")
        if gsd is not None and gsd <= 0:
            raise ServiceError(400, "invalid_gsd", "gsd_cm_per_px 必须为正数")
        return polygon, conf, buffer_ratio, buffer_m, gsd

    def inspect(
        self,
        image_bytes: bytes,
        *,
        corridor_polygon: Any,
        gsd_cm_per_px: Any = None,
        buffer_m: Any = None,
        buffer_ratio: Any = None,
        conf: Any = None,
        image_name: str | None = None,
    ) -> dict[str, Any]:
        if not image_bytes:
            raise ServiceError(400, "empty_image", "请求体为空，需要 JPEG/PNG 图片字节")
        if len(image_bytes) > self.max_upload_bytes:
            raise ServiceError(
                413, "payload_too_large",
                f"图片超过上限 {self.max_upload_bytes} 字节",
            )
        polygon, conf, buffer_ratio, buffer_m, gsd = self._validate_params(
            corridor_polygon,
            gsd_cm_per_px=gsd_cm_per_px, buffer_m=buffer_m,
            buffer_ratio=buffer_ratio, conf=conf,
        )

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ServiceError(400, "invalid_image", "无法解码图片，需为 JPEG/PNG 等常见格式")
        h, w = img.shape[:2]
        with self._lock:
            dets, meta = self.predict_fn(img, conf, self.iou)
        events = evaluate_detections(
            dets, polygon, w, h, buffer_ratio=buffer_ratio,
            buffer_m=buffer_m, gsd_cm_per_px=gsd, min_conf=conf,
        )
        summary = summarize_events(events)
        annotated = annotate_corridor_image(img, events, polygon)
        ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise ServiceError(500, "encode_failed", "标注图编码失败")
        b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        quality = assess_image_quality(img)
        metric_mode = gsd is not None
        buffer_px = max(1.0, buffer_m * 100.0 / gsd) if metric_mode else max(1.0, buffer_ratio * w)
        result = {
            "track": "corridor",
            "project": "powerline-uav-inspection",
            "task": "电力线路走廊外部隐患巡检（本地 HTTP 服务）",
            "model": {**meta, "weights": meta.get("weights") or self.weights_name},
            "image_size": [w, h],
            "image_name": sanitize_image_name(image_name),
            "corridor": {
                "polygon_norm": polygon,
                "mode": "metric_gsd" if metric_mode else "normalized_proxy",
                "buffer_ratio": buffer_ratio,
                "buffer_m": buffer_m if metric_mode else None,
                "gsd_cm_per_px": gsd,
                "buffer_px": round(buffer_px, 1),
            },
            "operating_point": {
                "conf": conf, "iou": self.iou, "imgsz": self.imgsz,
                "buffer_ratio": buffer_ratio, "buffer_m": buffer_m,
                "gsd_cm_per_px": gsd,
            },
            "image_quality": quality,
            "summary": summary,
            "events": events,
            "annotated_image_b64": b64,
            "human_review_required": True,
            "scope_note": (
                "模型在 VisDrone 交通目标上训练，本服务仅演示电力线路走廊外部隐患"
                "（车辆/人员/非机动车接近走廊）的检测与分级，不包含绝缘子、金具、"
                "鸟巢、导线断股等电力设备本体缺陷。GSD 与缓冲区为调用方输入/演示值，"
                "未做现场标定验证，不代表生产验收结论。"
            ),
        }
        item = self.ledger.record(result, image_name=image_name)
        result["review_id"] = item["review_id"]
        return result

    def inspect_batch_zip(
        self,
        zip_bytes: bytes,
        *,
        corridor_polygon: Any,
        gsd_cm_per_px: Any = None,
        buffer_m: Any = None,
        buffer_ratio: Any = None,
        conf: Any = None,
        include_annotated: bool = False,
    ) -> dict[str, Any]:
        """在内存中解压 ZIP，对其中图片共用同一走廊多边形逐张推理；单张失败不中断整批。"""
        polygon, conf, buffer_ratio, buffer_m, gsd = self._validate_params(
            corridor_polygon,
            gsd_cm_per_px=gsd_cm_per_px, buffer_m=buffer_m,
            buffer_ratio=buffer_ratio, conf=conf,
        )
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
                            data,
                            corridor_polygon=polygon,
                            gsd_cm_per_px=gsd,
                            buffer_m=buffer_m,
                            buffer_ratio=buffer_ratio,
                            conf=conf,
                            image_name=name,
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
                        "corridor": result["corridor"],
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
            "with_target": sum(1 for x in ok_items if x["summary"]["total"] > 0),
            "critical": sum(1 for x in ok_items if x["summary"]["max_level"] == "critical"),
            "no_target": sum(1 for x in ok_items if x["summary"]["total"] == 0),
            "events": sum(x["summary"]["total"] for x in ok_items),
            "events_critical": sum(x["summary"]["counts"]["critical"] for x in ok_items),
            "events_warn": sum(x["summary"]["counts"]["warn"] for x in ok_items),
            "events_info": sum(x["summary"]["counts"]["info"] for x in ok_items),
            "annotated_files": annotated_count,
        }
        metric_mode = gsd is not None
        payload: dict[str, Any] = {
            "track": "corridor",
            "project": "powerline-uav-inspection",
            "task": "电力线路走廊外部隐患巡检（本地 HTTP ZIP 批量）",
            "weights": self.weights_name,
            "corridor": {
                "polygon_norm": polygon,
                "mode": "metric_gsd" if metric_mode else "normalized_proxy",
                "buffer_ratio": buffer_ratio,
                "buffer_m": buffer_m if metric_mode else None,
                "gsd_cm_per_px": gsd,
            },
            "operating_point": {
                "conf": conf, "iou": self.iou, "imgsz": self.imgsz,
                "buffer_ratio": buffer_ratio, "buffer_m": buffer_m,
                "gsd_cm_per_px": gsd,
            },
            "totals": totals,
            "items": items,
            "human_review_required": True,
            "scope_note": (
                "ZIP 仅在本机内存中解压，不落盘；所有帧共用同一走廊多边形与缓冲参数，"
                "最多 50 张图片、ZIP 32 MB、解压总量 128 MB、单张 8 MB。仅演示走廊外部隐患"
                "代理检测与分级，不是电力设备缺陷检测；GSD/缓冲区为调用方假设值，"
                "所有结果均需人工复核。"
            ),
        }
        if include_annotated:
            payload["annotated_zip_b64"] = base64.b64encode(out_buf.getvalue()).decode("ascii")
        return payload

    def inspect_payload(self, payload: Any, *, name: str | None = None) -> dict[str, Any]:
        """解析 JSON 请求体：image_b64 + corridor_polygon + 可选参数。"""
        if not isinstance(payload, dict):
            raise ServiceError(400, "invalid_json", "请求体需要 JSON 对象")
        raw_b64 = payload.get("image_b64")
        if not isinstance(raw_b64, str) or not raw_b64.strip():
            raise ServiceError(400, "empty_image", "缺少 image_b64")
        text = raw_b64.strip()
        if text.startswith("data:") and "," in text:
            text = text.split(",", 1)[1]
        try:
            image_bytes = base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError):
            raise ServiceError(400, "invalid_image_b64", "image_b64 不是合法 Base64")
        if not image_bytes:
            raise ServiceError(400, "empty_image", "image_b64 解码后为空")
        if "corridor_polygon" not in payload:
            raise ServiceError(400, "invalid_corridor", "缺少 corridor_polygon")
        return self.inspect(
            image_bytes,
            corridor_polygon=payload.get("corridor_polygon"),
            gsd_cm_per_px=payload.get("gsd_cm_per_px"),
            buffer_m=payload.get("buffer_m"),
            buffer_ratio=payload.get("buffer_ratio"),
            conf=payload.get("conf"),
            image_name=payload.get("name") or name,
        )