"""本地 HTTP 推理服务：单张绝缘子缺陷检测（标准库 http.server + 确定性规则）。

仅用于本地演示 / 远程调试验证，不含鉴权、HTTPS、队列与复核状态持久化。
"""
from __future__ import annotations

import base64
import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .insulator import annotate_insulator_image, evaluate_defect_detections
from .quality import assess_image_quality

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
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

  <div class="grid">
    <div class="panel">
      <img id="preview" alt="模型标注结果">
    </div>
    <div class="panel">
      <div id="metrics"></div>
      <pre id="json" style="margin-top:12px"></pre>
    </div>
  </div>

  <footer>接口：POST /api/inspect（请求体为图片二进制，可选 ?conf=0.35&critical_conf=0.50）· 健康检查：GET /health。<br>
  边界：仅在 CPLID 公开数据集微调权重上做本地演示；缺陷部分含合成图像，验证集仅 170 张；服务未做鉴权/HTTPS/并发队列，不用于生产。</footer>
</div>
<script>
const fileEl = document.getElementById('file');
const confEl = document.getElementById('conf');
const btn = document.getElementById('go');
const statusEl = document.getElementById('status');
const preview = document.getElementById('preview');
const metrics = document.getElementById('metrics');
const jsonEl = document.getElementById('json');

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
    const res = await fetch('/api/inspect?conf=' + encodeURIComponent(confEl.value || '0.35'), {
      method: 'POST', headers: { 'Content-Type': file.type || 'application/octet-stream' }, body: file
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || ('HTTP ' + res.status));
    preview.src = 'data:image/jpeg;base64,' + data.annotated_image_b64;
    preview.style.display = 'block';
    const s = data.summary;
    metrics.appendChild(metric('缺陷候选', String(s.defect_count), s.defect_count > 0 ? 'crit' : 'ok'));
    metrics.appendChild(metric('严重 / 关注', s.critical_count + ' / ' + s.warn_count));
    metrics.appendChild(metric('绝缘子串', String(s.insulator_count)));
    metrics.appendChild(metric('图像质量', data.image_quality.status === 'ok' ? '正常' : data.image_quality.warning_codes.join(' / '), data.image_quality.status === 'ok' ? 'ok' : 'warn'));
    metrics.appendChild(metric('人工复核', '必需', 'warn'));
    const clean = Object.assign({}, data); delete clean.annotated_image_b64;
    jsonEl.textContent = JSON.stringify(clean, null, 2);
    statusEl.textContent = '完成';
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
    ):
        self.predict_fn = predict_fn
        self.weights_name = weights_name
        self.default_conf = float(default_conf)
        self.critical_conf = float(critical_conf)
        self.iou = float(iou)
        self.max_upload_bytes = int(max_upload_bytes)
        self._lock = threading.Lock()

    def inspect(
        self,
        image_bytes: bytes,
        *,
        conf: float | None = None,
        critical_conf: float | None = None,
    ) -> dict[str, Any]:
        if not image_bytes:
            raise ServiceError(400, "empty_image", "请求体为空，需要 JPEG/PNG 图片字节")
        if len(image_bytes) > self.max_upload_bytes:
            raise ServiceError(
                413, "payload_too_large",
                f"图片超过上限 {self.max_upload_bytes} 字节",
            )
        conf = self.default_conf if conf is None else float(conf)
        critical_conf = self.critical_conf if critical_conf is None else float(critical_conf)
        if not (0.0 < conf <= 1.0):
            raise ServiceError(400, "invalid_conf", "conf 必须在 (0, 1] 内")
        if not (conf <= critical_conf <= 1.0):
            raise ServiceError(400, "invalid_critical_conf", "critical_conf 必须在 [conf, 1] 内")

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
        return {
            "project": "powerline-uav-inspection",
            "task": "绝缘子缺陷检测（本地 HTTP 服务）",
            "model": {**meta, "weights": meta.get("weights") or self.weights_name},
            "image_size": [w, h],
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


def _query_float(query: dict[str, list[str]], key: str) -> float | None:
    raw = query.get(key)
    if not raw:
        return None
    try:
        return float(raw[0])
    except (TypeError, ValueError):
        raise ServiceError(400, "invalid_query", f"查询参数 {key} 需要数字")


def create_server(
    host: str,
    port: int,
    service: InspectionService,
) -> ThreadingHTTPServer:
    """创建可测试的本地 HTTP 服务（create_server 后调用 serve_forever）。"""

    class Handler(BaseHTTPRequestHandler):
        server_version = "PowerlineInspect/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: N802
            return

        def _send(self, status: int, data: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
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
            path = urlparse(self.path).path
            if path == "/":
                self._send(200, PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/health":
                self._json(200, {
                    "status": "ok",
                    "service": "powerline-insulator-inspection",
                    "weights": service.weights_name,
                    "max_upload_bytes": service.max_upload_bytes,
                    "endpoints": {
                        "upload_page": "/",
                        "inspect": "POST /api/inspect",
                        "health": "GET /health",
                    },
                })
            else:
                self._json(404, {"error": "not_found", "message": f"未知路径: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path not in ("/api/inspect", "/inspect"):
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
                result = service.inspect(data, conf=conf, critical_conf=critical_conf)
            except ServiceError as err:
                self._error(err)
                return
            except Exception:
                traceback.print_exc()
                self._error(ServiceError(500, "inference_failed", "推理过程发生内部错误"))
                return
            self._json(200, result)

    return ThreadingHTTPServer((host, port), Handler)