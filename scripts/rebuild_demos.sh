#!/usr/bin/env bash
# 一键重建演示产物：走廊批处理、绝缘子批处理、多帧时序、统一复核单、评估报告页（若 docs/corridor_val_eval.json 存在）、鲁棒性报告页（若 docs/cplid_robustness.json 存在）。
# 需要两个本地权重（不入库），可通过环境变量覆盖：
#   UAV_WEIGHTS         轨道 A YOLO11n VisDrone 权重
#   CPLID_WEIGHTS       轨道 B CPLID 微调权重
#   CPLID_IMAGES_DIR    含 000/010/123/0071/0094 五张验证图的目录
#   OUT_ROOT            输出根目录（默认 demo；可设为 /tmp/xxx 做旁路重建）
set -euo pipefail
cd "$(dirname "$0")/.."

UAV_WEIGHTS="${UAV_WEIGHTS:-/home/user/Doubao/chats/38456112823387650/uav2/repo_clone/uav_y11n_960_v31_best.pt}"
CPLID_WEIGHTS="${CPLID_WEIGHTS:-/home/user/Doubao/chats/38460609917498626/.cache/weights/cplid_y11n_640_best.pt}"
CPLID_IMAGES_DIR="${CPLID_IMAGES_DIR:-/home/user/Doubao/chats/38460609917498626/.cache/cplid_yolo/images/val}"
OUT_ROOT="${OUT_ROOT:-demo}"

for f in "$UAV_WEIGHTS" "$CPLID_WEIGHTS"; do
  if [[ ! -f "$f" ]]; then echo "missing weights: $f" >&2; exit 1; fi
done
if [[ ! -d "$CPLID_IMAGES_DIR" ]]; then echo "missing CPLID images dir: $CPLID_IMAGES_DIR" >&2; exit 1; fi

mkdir -p "$OUT_ROOT"
echo "[1/6] track A corridor batch"
python3 inspect_batch.py \
  --manifest demo/batch_manifest.json \
  --weights "$UAV_WEIGHTS" \
  --out-dir "$OUT_ROOT/batch" \
  --imgsz 960

echo "[2/6] track B insulator batch (5 demo images)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
for stem in 000 010 123 0071 0094; do
  src="$CPLID_IMAGES_DIR/${stem}.jpg"
  if [[ ! -f "$src" ]]; then echo "missing CPLID demo image: $src" >&2; exit 1; fi
  ln -s "$src" "$STAGE/${stem}.jpg"
done
python3 inspect_insulator_batch.py \
  --images-dir "$STAGE" \
  --weights "$CPLID_WEIGHTS" \
  --out-dir "$OUT_ROOT/insulator_batch" \
  --name cplid_demo_5_images \
  --imgsz 640 --conf 0.35

echo "[3/6] track A multi-frame sequence"
python3 inspect_sequence.py \
  --manifest demo/sequence_manifest.json \
  --weights "$UAV_WEIGHTS" \
  --out-dir "$OUT_ROOT/sequence" \
  --imgsz 960

echo "[4/6] unified sortie review"
FAILURE_ARGS=()
if [[ -f "$OUT_ROOT/failure_cases/index.html" ]]; then
  FAILURE_ARGS=(--failure-gallery "$OUT_ROOT/failure_cases/index.html")
fi
python3 build_sortie_report.py \
  --corridor-report "$OUT_ROOT/batch/batch_report.json" \
  --insulator-report "$OUT_ROOT/insulator_batch/insulator_batch_report.json" \
  --sequence-report "$OUT_ROOT/sequence/sequence_report.json" \
  "${FAILURE_ARGS[@]}" \
  --out-dir "$OUT_ROOT/sortie_report" \
  --name demo_sortie --max-each 4

if [[ -f docs/corridor_val_eval.json ]]; then
  echo "[5/6] corridor eval report"
  python3 build_corridor_eval_report.py \
    --report docs/corridor_val_eval.json \
    --out-dir "$OUT_ROOT/sortie_report/eval"
fi

if [[ -f docs/cplid_robustness.json ]]; then
  echo "[6/6] insulator robustness report"
  python3 build_insulator_robustness_report.py \
    --report docs/cplid_robustness.json \
    --out-dir "$OUT_ROOT/sortie_report/robustness"
fi

echo "done: $OUT_ROOT"
