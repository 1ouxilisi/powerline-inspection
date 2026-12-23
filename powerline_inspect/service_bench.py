"""本地 HTTP 巡检服务的客户端视角延迟/并发基准（标准库，无新依赖）。

用于量化单机 CPU 上「线程锁串行推理」的真实表现：并发提高时总吞吐是否提升、
尾延迟如何变化。默认同一台机器既跑服务又跑压测客户端，结果只代表本机演示环境。
"""
from __future__ import annotations

import base64
import json
import math
import platform
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Sequence


def nearest_rank_ms(values_ms: Sequence[float], q: float) -> float | None:
    """最近秩百分位（不插值），对少量并发样本更保守、可手算复核。"""
    if not values_ms:
        return None
    if not (0.0 < q <= 1.0):
        raise ValueError("q 必须在 (0, 1] 内")
    xs = sorted(float(x) for x in values_ms)
    rank = max(1, math.ceil(q * len(xs)))
    return round(xs[rank - 1], 1)


def summarize_latencies(values_ms: Sequence[float]) -> dict[str, Any]:
    if not values_ms:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None, "max_ms": None}
    xs = [float(x) for x in values_ms]
    return {
        "count": len(xs),
        "p50_ms": nearest_rank_ms(xs, 0.50),
        "p95_ms": nearest_rank_ms(xs, 0.95),
        "mean_ms": round(sum(xs) / len(xs), 1),
        "max_ms": round(max(xs), 1),
    }


def build_corridor_payload(
    image_bytes: bytes,
    *,
    polygon: Any,
    gsd_cm_per_px: Any = None,
    buffer_m: Any = None,
    buffer_ratio: Any = None,
    conf: Any = None,
    name: str = "",
) -> bytes:
    """构造 POST /api/corridor/inspect 的 JSON 请求体（与上传页同字段）。"""
    payload: dict[str, Any] = {
        "image_b64": base64.b64encode(image_bytes).decode("ascii"),
        "corridor_polygon": polygon,
    }
    if gsd_cm_per_px is not None:
        payload["gsd_cm_per_px"] = gsd_cm_per_px
    if buffer_m is not None:
        payload["buffer_m"] = buffer_m
    if buffer_ratio is not None:
        payload["buffer_ratio"] = buffer_ratio
    if conf is not None:
        payload["conf"] = conf
    if name:
        payload["name"] = name
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _post_once(url: str, data: bytes, content_type: str, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=data, method="POST", headers={"Content-Type": content_type},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            status = resp.status
        return {
            "ok": 200 <= status < 300,
            "status": status,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "bytes": len(body),
        }
    except urllib.error.HTTPError as err:
        try:
            err.read()
        except Exception:
            pass
        return {
            "ok": False,
            "status": int(err.code),
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "error": f"HTTP {err.code}",
        }
    except Exception as err:  # 超时或连接失败：记为错误样本，不中断其余并发任务
        return {
            "ok": False,
            "status": 0,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "error": type(err).__name__,
        }


def run_endpoint_level(
    url: str,
    data: bytes,
    content_type: str,
    *,
    requests: int = 4,
    concurrency: int = 1,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """对同一 URL 并发发送 requests 个请求，返回成功/失败、延迟分位与吞吐。"""
    if requests <= 0 or concurrency <= 0:
        raise ValueError("requests 与 concurrency 必须为正数")
    workers = min(concurrency, requests)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_post_once, url, data, content_type, timeout)
            for _ in range(requests)
        ]
        results = [f.result() for f in futures]
    wall_s = time.perf_counter() - t0
    latencies = [r["latency_ms"] for r in results]
    ok_count = sum(1 for r in results if r["ok"])
    errors = [r.get("error") or f"HTTP {r.get('status')}" for r in results if not r["ok"]]
    out: dict[str, Any] = {
        "requests": requests,
        "concurrency": workers,
        "ok": ok_count,
        "errors": len(errors),
        "error_samples": errors[:3],
        "wall_s": round(wall_s, 3),
        "rps": round(requests / wall_s, 3) if wall_s > 0 else None,
        **summarize_latencies(latencies),
        "response_bytes_max": max((r.get("bytes", 0) for r in results), default=0),
    }
    return out


def fetch_health(base_url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_benchmark(
    base_url: str,
    *,
    corridor_image_bytes: bytes,
    corridor_polygon: Any,
    corridor_options: dict[str, Any] | None = None,
    insulator_image_bytes: bytes | None = None,
    insulator_conf: float | None = None,
    requests: int = 4,
    concurrencies: Sequence[int] = (1, 2, 4),
    timeout: float = 120.0,
    corridor_name: str = "sample_road.jpg",
    insulator_name: str = "insulator_val.jpg",
) -> dict[str, Any]:
    """先预热一次，再对走廊单图与绝缘子单图按并发档位依次实测。"""
    base = base_url.rstrip("/")
    health = fetch_health(base)
    opts = dict(corridor_options or {})
    cor_body = build_corridor_payload(
        corridor_image_bytes,
        polygon=corridor_polygon,
        gsd_cm_per_px=opts.get("gsd_cm_per_px"),
        buffer_m=opts.get("buffer_m"),
        buffer_ratio=opts.get("buffer_ratio"),
        conf=opts.get("conf"),
        name=corridor_name,
    )
    cor_url = base + "/api/corridor/inspect"
    ins_url = None
    if insulator_image_bytes is not None:
        conf = 0.35 if insulator_conf is None else insulator_conf
        ins_url = base + f"/api/inspect?conf={conf}&name={insulator_name}"

    warmup = {
        "corridor": _post_once(cor_url, cor_body, "application/json", timeout)["ok"],
    }
    if ins_url is not None:
        warmup["insulator"] = _post_once(ins_url, insulator_image_bytes, "image/jpeg", timeout)["ok"]

    levels: list[dict[str, Any]] = []
    for c in concurrencies:
        c = int(c)
        level: dict[str, Any] = {"concurrency": c}
        level["corridor_inspect"] = run_endpoint_level(
            cor_url, cor_body, "application/json",
            requests=requests, concurrency=c, timeout=timeout,
        )
        if insulator_image_bytes is not None and ins_url is not None:
            level["insulator_inspect"] = run_endpoint_level(
                ins_url, insulator_image_bytes, "image/jpeg",
                requests=requests, concurrency=c, timeout=timeout,
            )
        levels.append(level)

    parameters: dict[str, Any] = {
        "corridor": {
            "image_bytes": len(corridor_image_bytes),
            "polygon_points": len(corridor_polygon),
            "options": opts,
        },
        "insulator": (
            {"image_bytes": len(insulator_image_bytes), "conf": insulator_conf or 0.35}
            if insulator_image_bytes is not None else None
        ),
    }
    return {
        "project": "powerline-uav-inspection",
        "report_type": "service_latency_bench",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_url": base,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "note": "客户端与服务端在同一台主机 CPU 上运行，客户端延迟含序列化/传输/队列等待；不是边缘设备实测。",
        },
        "service": {
            "weights": health.get("weights"),
            "corridor_weights": health.get("corridor_weights"),
            "corridor_enabled": health.get("corridor_enabled"),
            "review_items_at_start": health.get("review_items"),
        },
        "warmup_ok": warmup,
        "requests_per_endpoint": requests,
        "levels": levels,
        "scope_note": (
            "本地演示服务的客户端视角延迟基准；服务端推理用线程锁串行调用预测器，"
            "并发请求会排队，吞吐不随并发线性增长。主机 CPU 结果不代表 Jetson/瑞芯微等"
            "边缘设备性能，也不构成生产容量规划。"
        ),
    }