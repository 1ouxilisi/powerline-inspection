#!/usr/bin/env python3
"""对运行中的本地巡检服务做客户端视角的延迟/并发基准。

示例：
  python3 benchmark_service.py --base-url http://127.0.0.1:8768 \
    --corridor-image demo/sample_road.jpg --corridor-config corridor.example.json \
    --insulator-image /path/to/018.jpg --requests 4 --concurrency 1,2,4 \
    --out docs/service_bench.json

说明：默认同一台主机既跑服务又跑客户端；服务端用锁串行推理，并发主要带来排队等待。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from powerline_inspect.service_bench import run_benchmark


def main() -> int:
    ap = argparse.ArgumentParser(description="本地巡检服务延迟/并发基准")
    ap.add_argument("--base-url", default="http://127.0.0.1:8768")
    ap.add_argument("--corridor-image", default="demo/sample_road.jpg")
    ap.add_argument("--corridor-config", default="corridor.example.json")
    ap.add_argument("--corridor-conf", type=float, default=0.25)
    ap.add_argument("--insulator-image", default="", help="可选：绝缘子验证图路径（不传则只测走廊接口）")
    ap.add_argument("--insulator-conf", type=float, default=0.35)
    ap.add_argument("--requests", type=int, default=4, help="每个端点每个并发档位的请求数")
    ap.add_argument("--concurrency", default="1,2,4", help="逗号分隔的并发档位，如 1,2,4")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--out", default="docs/service_bench.json")
    args = ap.parse_args()

    concurrency = [int(x) for x in args.concurrency.split(",") if x.strip()]
    if not concurrency or any(c <= 0 for c in concurrency):
        raise SystemExit("--concurrency 需要正整数，如 1,2,4")
    if args.requests <= 0:
        raise SystemExit("--requests 必须为正数")
    cor_path = Path(args.corridor_image)
    cfg_path = Path(args.corridor_config)
    if not cor_path.is_file():
        raise SystemExit(f"走廊样例图不存在: {cor_path}")
    if not cfg_path.is_file():
        raise SystemExit(f"走廊配置不存在: {cfg_path}")
    corridor_bytes = cor_path.read_bytes()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    opts = {
        "gsd_cm_per_px": cfg.get("gsd_cm_per_px"),
        "buffer_m": cfg.get("buffer_m"),
        "conf": args.corridor_conf,
    }
    ins_bytes = None
    if args.insulator_image:
        ins_path = Path(args.insulator_image)
        if not ins_path.is_file():
            raise SystemExit(f"绝缘子样例图不存在: {ins_path}")
        ins_bytes = ins_path.read_bytes()

    report = run_benchmark(
        args.base_url,
        corridor_image_bytes=corridor_bytes,
        corridor_polygon=cfg.get("polygon"),
        corridor_options=opts,
        insulator_image_bytes=ins_bytes,
        insulator_conf=args.insulator_conf,
        requests=args.requests,
        concurrencies=concurrency,
        timeout=args.timeout,
        corridor_name=cor_path.name,
        insulator_name=Path(args.insulator_image).name if args.insulator_image else "insulator_val.jpg",
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"service: {report['service']}  warmup_ok={report['warmup_ok']}")
    for level in report["levels"]:
        parts = [f"c={level['concurrency']}"]
        for key in ("corridor_inspect", "insulator_inspect"):
            if key in level:
                r = level[key]
                parts.append(
                    f"{key}: ok={r['ok']}/{r['requests']} p50={r['p50_ms']}ms "
                    f"p95={r['p95_ms']}ms rps={r['rps']}"
                )
        print("  " + " | ".join(parts))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())