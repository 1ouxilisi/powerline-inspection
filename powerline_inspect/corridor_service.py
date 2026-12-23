"""轨道 A（走廊外部隐患代理）本地 HTTP 服务核心：JSON + Base64 单图接口。

复用确定性走廊规则（powerline_inspect.rules）与现有标注样式，不引入新模型。
"""
from __future__ import annotations

import base64
import binascii
import math
import threading
from typing import Any, Callable

import cv2
import numpy as np

from .inference import LEVEL_COLORS
from .quality import assess_image_quality
from .review_ledger import ReviewLedger, sanitize_image_name
from .rules import evaluate_detections, summarize_events
from .service import MAX_UPLOAD_BYTES, ServiceError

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

  <footer>接口：POST /api/corridor/inspect（JSON：image_b64 + corridor_polygon，可选 gsd_cm_per_px / buffer_m / buffer_ratio / conf / name）· 复核台账与绝缘子页共享：GET /api/reviews、POST /api/reviews/{id}/status、GET /api/reviews/export · 健康检查：GET /health。<br>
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
        self.ledger = ledger if ledger is not None else ReviewLedger()
        self._lock = threading.Lock()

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