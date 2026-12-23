#!/usr/bin/env python3
"""离线把统一复核单导出的复核 JSON 合并回服务台账导出 JSON。

用法（无需启动本地服务）：
  python3 apply_review_export.py \
    --service-export service_review_export.json \
    --review-export review_state_demo_sortie.json \
    --out service_review_export.updated.json

只更新 review_queue 中已存在且 track+id 匹配的条目；未知/非法条目跳过并写入汇总。
不包含鉴权或多人并发协调；用于本地演示与离线审阅记录整理，不是工单系统。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from powerline_inspect.review_ledger import merge_review_state_into_export


def main() -> int:
    ap = argparse.ArgumentParser(description="离线回写统一复核状态到服务台账导出 JSON")
    ap.add_argument("--service-export", required=True, help="GET /api/reviews/export 保存的 service_review_ledger JSON")
    ap.add_argument("--review-export", required=True, help="统一复核单页面导出的 review_state_*.json")
    ap.add_argument("--out", default=None, help="输出路径；默认在输入名后追加 .updated.json")
    args = ap.parse_args()
    src = Path(args.service_export)
    review = Path(args.review_export)
    export_payload = json.loads(src.read_text(encoding="utf-8"))
    review_payload = json.loads(review.read_text(encoding="utf-8"))
    merged, summary = merge_review_state_into_export(export_payload, review_payload)
    out = Path(args.out) if args.out else src.with_name(src.stem + ".updated.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "summary": summary, "totals": merged["totals"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
