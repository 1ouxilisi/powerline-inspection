#!/usr/bin/env python3
"""把走廊批处理与绝缘子批处理的输出汇总成统一复核单（不重新推理）。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from powerline_inspect.sortie import build_sortie_report, write_sortie_outputs


def main() -> int:
    ap = argparse.ArgumentParser(description="电力巡检统一复核单生成器")
    ap.add_argument("--corridor-report", default="demo/batch/batch_report.json")
    ap.add_argument("--insulator-report", default="demo/insulator_batch/insulator_batch_report.json")
    ap.add_argument("--sequence-report", default=None,
                    help="可选：多帧时序 sequence_report.json；传入后复核单会链接时序看板")
    ap.add_argument("--failure-gallery", default=None,
                    help="可选：失败样例页 index.html；传入后复核单会链接已知失败样例")
    ap.add_argument("--out-dir", default="demo/sortie_report")
    ap.add_argument("--name", default="demo_sortie")
    ap.add_argument("--max-each", type=int, default=4)
    args = ap.parse_args()

    corridor = json.loads(Path(args.corridor_report).read_text(encoding="utf-8"))
    insulator = json.loads(Path(args.insulator_report).read_text(encoding="utf-8"))
    sequence = (json.loads(Path(args.sequence_report).read_text(encoding="utf-8"))
                if args.sequence_report else None)
    out_dir = Path(args.out_dir)
    out_abs = out_dir.resolve()
    corridor_dir = Path(args.corridor_report).resolve().parent
    insulator_dir = Path(args.insulator_report).resolve().parent
    # 从输出 HTML 所在目录出发的相对路径，保证换目录也能点开
    corridor_root = Path(os.path.relpath(corridor_dir, out_abs)).as_posix()
    insulator_root = Path(os.path.relpath(insulator_dir, out_abs)).as_posix()
    sequence_root = "sequence"
    if sequence is not None:
        seq_dir = Path(args.sequence_report).resolve().parent
        sequence_root = Path(os.path.relpath(seq_dir, out_abs)).as_posix()
    failure_rel = None
    if args.failure_gallery:
        failure_rel = Path(os.path.relpath(Path(args.failure_gallery).resolve(), out_abs)).as_posix()
    report = build_sortie_report(
        corridor, insulator, sequence=sequence,
        failure_gallery_rel=failure_rel, name=args.name,
        generated_at=datetime.now().isoformat(timespec="seconds"),
        corridor_root=corridor_root,
        insulator_root=insulator_root,
        sequence_root=sequence_root,
        max_each=args.max_each,
    )
    artifacts = write_sortie_outputs(out_dir, report)
    print(json.dumps({"totals": report["totals"], "artifacts": artifacts},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
