# 电力线路无人机巡检 · 走廊隐患 + 绝缘子缺陷（MVP v0.2）

[![tests](https://github.com/1ouxilisi/powerline-inspection/actions/workflows/tests.yml/badge.svg)](https://github.com/1ouxilisi/powerline-inspection/actions/workflows/tests.yml)

**启动日期：2026-12-23** · 状态：两条线均已跑通（轨道 A：走廊外部隐患单图/批处理/GSD/看板/多帧时序聚合；轨道 B：CPLID 绝缘子缺陷 YOLO11n 微调/评测/批量巡检看板/ONNX 主机 CPU 延迟基准；两轨结果可汇总为统一复核单并链接已知失败样例；单图/批处理前置图像质量提示；本地 HTTP 推理服务 + 上传页 + ZIP 批量接口 + 服务端复核台账（筛选/搜索/分页、JSON/CSV 导出，可选落盘）；双轨统一服务（绝缘子 + 走廊，含走廊 ZIP 批量与逐图 corridor_manifest.json，共享台账）；2×2 重叠切片融合实验；服务延迟/并发基准；轨道 A 可选 ONNX 推理路径（非等价、未加速）；统一复核单可在浏览器内导入本地服务导出的 service_review_ledger JSON（示例 5 条，仅浏览器内展示），导出的复核 JSON 可通过上传页“导入复核 JSON”或离线 apply_review_export.py 回写服务台账（按 track+id 匹配、未知/非法跳过、备注保留、幂等）；轨道 A 走廊代理评估（VisDrone val 548 张泄漏审计：300 训练重叠 / 100 旧验证 / 148 干净留出；clean_holdout PT mAP50 0.2682、事件 F1 0.503，ONNX 0.2726 / 0.505）；轨道 B ONNX 鲁棒性压力测试（9 种合成退化 × 170 张 CPLID val：最差缺陷图召回 46/50，正常图全程 0 误报；JPEG Q30 框 F1 0.951）；台账筛选/分页与 CSV 导出；100 项单测通过）

- **轨道 A · 走廊外部隐患**：复用已有 YOLO11n / VisDrone 航拍检测能力，检测进入线路走廊或缓冲带的车辆、行人和非机动车，按目标类型、置信度和走廊邻近度给出 `critical / warn / info` 三级风险。这里的“走廊”是图像内归一化多边形；未提供 GSD 时风险分为像素代理，提供 GSD 时按调用方输入换算米制距离。
- **复核台账筛选与 CSV 导出**：`GET /api/reviews` 支持 `status`、`track`、`q`（编号/图片/问题/摘要/备注子串）、`limit`（1–200）、`offset` 筛选分页，响应保留全局 `totals` 并新增 `selection`（`matched` / `returned` / `offset` / `limit` / `filters`）；`GET /api/reviews/export.csv` 按当前筛选导出带 UTF-8 BOM 的 CSV，对前导 `= + - @` 等做公式注入前缀转义。上传页新增状态/轨道/关键词筛选栏、“导出筛选 CSV”按钮与筛选计数。实测示例 5 条台账筛选 `track=corridor&q=目标` 匹配 3 条；`track=corridor&status=flagged` 导出 1 行。详见 `docs/API_SERVICE.md` 与 `docs/service_review_filter_screenshot.png`。
- **复核状态回写闭环**：本地服务 `POST /api/reviews/import` 与离线 `apply_review_export.py` 可把统一复核单导出的 `review_state_*.json` 合并回服务台账；上传页新增“导入复核 JSON”按钮并显示匹配/变更/未知/无效数量。只更新已存在条目（track+id 匹配），未知/非法条目只计数跳过，状态/备注未变化时幂等且不更新时间戳；浏览器导出不含备注时保留服务端原备注。实测 3 条台账导入 2 条匹配 + 1 条未知：`导入完成：匹配 2 条（变更 2，未知 1，无效 0）`，备注保留、重复导入 changed=0；详见 `docs/API_SERVICE.md` 与 `docs/service_review_import_screenshot.png`。
- **轨道 B 鲁棒性压力测试（实验评估）**：`evaluate_insulator_robustness.py` 在 CPLID val 170 张（50 缺陷图 + 120 正常图）上对同一张图施加 9 种确定性合成退化（亮度/对比度、σ=1/2 高斯模糊、JPEG Q30、0.5× 降采样再放大、σ=12 高斯噪声），固定 ONNX 运行点 640 / conf 0.35 逐张推理。clean 基线 48/50 缺陷图、0/120 正常图误报、49 预测 defect 框 = 48 TP + 1 FP + 2 FN（框 F1 0.970）；最差缺陷图召回为 σ=2 模糊 46/50（0.920），最差框 F1 为 JPEG Q30 0.951（48 TP + 3 FP + 2 FN），9 个条件正常图均 0 误报。结果写入 `docs/cplid_robustness.json`，在线页 `/powerline/robustness/`；仅是同一批验证图上的合成退化敏感度，不是现场泛化或鲁棒性训练。
- **轨道 A 走廊代理评估（防泄漏）**：`evaluate_corridor.py` 在完整 VisDrone val 548 张上重算检测 mAP 与走廊事件指标，并按文件名把 548 张拆成 train_seen 300（旧训练子集，直接从验证集泄漏）、legacy_val 100（旧验证/模型选择）与 clean_holdout 148（唯一干净留出）。主口径 clean_holdout：PT mAP50 0.2682 / mAP50-95 0.1552，工作点 P/R/F1 0.583/0.436/0.499，走廊事件 P/R/F1 0.613/0.426/0.503；ONNX 0.2726/0.1585、事件 0.609/0.431/0.505。548 张全量 mAP50 0.3026（PT）/0.3047（ONNX）因 300 张训练重叠而偏高，只作泄漏对照；合成走廊与 160 px 缓冲区使 clean_holdout 每张图都有 GT 事件，图像级 148/148 不具区分度，详见 `docs/corridor_val_eval.json` 与在线报告 `/powerline/eval/`。
- **轨道 B · 绝缘子缺陷**：在公开 CPLID 数据集上微调 YOLO11n，直接检测 `insulator` 与 `defect`，验证集 mAP50 0.961；运行点扫描推荐 `imgsz=640、conf=0.35`（缺陷图级召回 48/50，defect 框 P 0.98，全验证集仅 1 个 FP）；详见 `docs/CPLID_FINETUNE.md`。

> 一页纸简介：[`docs/powerline-inspection-one-pager.pdf`](docs/powerline-inspection-one-pager.pdf)（源文件 `docs/one-pager-zh.html`）。
>
> 面试/演示讲解：[`docs/INTERVIEW_AND_DEMO_KIT.md`](docs/INTERVIEW_AND_DEMO_KIT.md)（30 秒介绍、2 分钟演示路径、高频追问与边界）。

> **边界先说清楚**：轨道 A 不检测电力设备本体缺陷，也不把 VisDrone 交通类结果包装成电力缺陷精度；轨道 B 只在 CPLID 上微调（缺陷部分含合成图像、验证集 170 张），属于真实数据集上的可复现实验，仍不是现场生产成品。两条线的缺陷/风险结论均不构成生产验收结论，所有报告强制 `human_review_required: true`。

## 它现在能做什么

- 输入一张航拍图 + 走廊多边形 JSON（归一化坐标 0–1）
- 用 YOLO11n 权重（`imgsz=960`）检测 VisDrone 10 类目标
- 按公开、确定性的规则逐目标打分并分级
- 输出带走廊叠加层和分级框的标注图，以及可审计的 JSON 报告
- **批处理**：一次加载权重处理多张巡检图（支持逐图走廊 manifest），按风险排序，输出 `batch_report.json`、`batch_summary.csv` 和本地 HTML 巡检看板
- **绝缘子缺陷（轨道 B）**：`prepare_cplid.py` → `train_cplid.py` → `eval_cplid.py` → `inspect_insulator.py`，支持单图与批量目录，输出 `insulator`/`defect` 框、分级报告、逐图标注与 HTML 看板
- **多帧时序聚合**：`inspect_sequence.py` 把相邻帧同类事件按 IoU / 中心距贪心关联成 track，输出 `sequence_report.json` 与时间线看板（演示序列由同一张样例图平移裁剪，仅验证聚合/去重逻辑）
- **统一复核单**：把轨道 A 与轨道 B 的批处理 JSON 汇总为同一 HTML 复核队列（按分数/置信度展示排序，显式标注不同数据源与人工复核要求）；页面可导入本地双轨服务导出的 `service_review_ledger` JSON（`service_review_export.example.json` 为真实导出示例：3 张走廊批量 + 2 张绝缘子单图，共 5 条，其中 2 已复核 / 1 存疑 / 2 待复核），按 `track:id` 去重后追加到队列，可继续筛选、标记和导出（导出项带 `origin: "service"`），导入条目只在当前浏览器内显示、不上传服务器也不写回服务台账
- **图像质量前置检查**：单图与批处理在推理前计算分辨率、拉普拉斯清晰度与曝光统计，在逐图报告写 `image_quality`、批量看板标出质量提示；阈值是工程初值，仅提示人工优先查看，不拦截流程
- **本地 HTTP 服务**：`serve_insulator.py` 加载轨道 B 权重，提供 `GET /` 上传页、`GET /health`、`POST /api/inspect`（单图）与 `POST /api/inspect_batch`（ZIP 内存解压逐张推理，上限 50 张 / 32 MB，可选返回标注图 ZIP）；`serve_inspection.py` 同时加载双轨权重，增加轨道 A 页面 `GET /corridor`、`POST /api/corridor/inspect`（JSON + Base64，支持归一化代理与 GSD 米制缓冲两种模式）与 `POST /api/corridor/inspect_batch`（原始 ZIP + 查询参数作默认值；ZIP 根目录 `corridor_manifest.json` 可按文件名逐图覆盖多边形/GSD/buffer/conf，兼容离线 `inspect_batch.py` 的 items 格式）；两条入口共用单进程复核台账（`GET /api/reviews` 支持 `status`/`track`/`q`/`limit`/`offset` 筛选分页、`POST /api/reviews/{id}/status`、`GET /api/reviews/export`、`GET /api/reviews/export.csv`，可选 `--review-log` 原子写 JSON 文件）；标准库实现，无 Web 框架依赖；仅本地演示，无鉴权/HTTPS/队列/多用户工单
- 附带真实样例的端到端演示与单元测试

## 快速开始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 -m unittest discover -s tests -v

python3 inspect_image.py \
  --image demo/sample_road.jpg \
  --weights /path/to/uav_y11n_960_v31_best.pt \
  --corridor corridor.example.json \
  --out-dir demo \
  --imgsz 960
```

GitHub Actions（`.github/workflows/tests.yml`）在每次 push / PR 时用 Python 3.10 与 3.12 各跑一遍同一套 100 项单测，并运行 `scripts/check_demo_artifacts.py` 校验五个演示 JSON 与 `docs/corridor_val_eval.json`、`docs/cplid_robustness.json` 的汇总数字、7 个看板的 60 处本地链接、复核单台账导入/评估入口和 1 页一页纸；CI 只安装 `numpy` 与 `opencv-python-headless`，不下载模型权重。

### 一键重建演示产物

`scripts/rebuild_demos.sh` 按顺序重建四个演示目录（走廊批处理 → 绝缘子批处理 → 多帧时序 → 统一复核单）；失败样例图库由 `build_failure_gallery.py` 从完整验证集批量输出单独生成，需要两个本地权重（不入库），路径可用环境变量覆盖：

```bash
UAV_WEIGHTS=/path/to/uav_y11n_960_v31_best.pt \
CPLID_WEIGHTS=/path/to/cplid_y11n_640_best.pt \
CPLID_IMAGES_DIR=/path/to/cplid_val_images \
OUT_ROOT=/tmp/powerline_demo \
bash scripts/rebuild_demos.sh
```

`CPLID_IMAGES_DIR` 只需含演示用的 `000/010/123/0071/0094.jpg` 五张；脚本会临时软链它们，不会复制完整验证集。已实测旁路重建到 `/tmp` 后四份 JSON 的 `totals` 与仓库 `demo/` 完全一致（84 事件 / 5 图 3 缺陷 / 145 事件 60 track / 6 条复核队列）。

无权重环境可运行：

```bash
python3 scripts/check_demo_artifacts.py
```

该脚本校验五个演示 JSON 与 `docs/corridor_val_eval.json`、`docs/cplid_robustness.json` 的关键汇总、7 个看板（含评估页与鲁棒性页）的 60 处本地链接、复核单台账导入/评估入口、走廊评估泄漏切片计数（548/300/100/148）、鲁棒性 9 种扰动与 clean 基线（48/50、0/120、48 TP + 1 FP + 2 FN）、切片融合 JSON 的指标与 overlap 敏感性、以及一页纸 PDF 是否仍为 1 页；CI 也会执行它。

权重来自旧 UAV 项目（ModelScope：`hongxin123/uav-yolo11n-visdrone-640` 对应 2.0，v3.1 权重为本地 `uav_y11n_960_v31_best.pt`）。仓库不存权重，只存代码、配置、演示样例和结果。

批量巡检（manifest 里每张图各自带走廊多边形，适合不同杆塔区段）：

```bash
python3 inspect_batch.py \
  --manifest demo/batch_manifest.json \
  --weights /path/to/uav_y11n_960_v31_best.pt \
  --out-dir demo/batch \
  --imgsz 960
```

输出在 `demo/batch/`：逐图标注与 JSON 在 `items/`，汇总为 `batch_report.json`、`batch_summary.csv` 和 `index.html`（本地浏览器直接打开看板）。也可以用 `--images-dir <目录> --corridor corridor.example.json` 让目录内图片共用同一走廊配置。

多帧时序聚合（manifest 按时间排列帧，逐帧带走廊）：

```bash
python3 inspect_sequence.py \
  --manifest demo/sequence_manifest.json \
  --weights /path/to/uav_y11n_960_v31_best.pt \
  --out-dir demo/sequence --imgsz 960
```

### 轨道 B：CPLID 绝缘子缺陷（不把 A 的指标混进来）

```bash
# 1. 下载 CPLID 后转 YOLO（848 张：600 正常 + 248 含缺陷）
python3 prepare_cplid.py --cplid-root <CPLID_ROOT> --out-dir <YOLO_DIR>
# 2. CPU 6 轮微调（4 vCPU 约 14 分钟）
python3 train_cplid.py --data <YOLO_DIR>/data.yaml --weights yolo11n.pt \
  --epochs 6 --imgsz 640 --batch 8 --workers 2 --device cpu --project <RUN_DIR>
# 3. 指标 + 缺陷运行点 + imgsz×conf 扫描
python3 eval_cplid.py --weights <RUN_DIR>/cplid_y11n_640/weights/best.pt \
  --data <YOLO_DIR>/data.yaml --out docs/cplid_metrics.json
python3 sweep_cplid.py --weights <RUN_DIR>/cplid_y11n_640/weights/best.pt \
  --data <YOLO_DIR>/data.yaml --out docs/cplid_sweep.json
# 4. 单图缺陷巡检
python3 inspect_insulator.py --image <IMAGE> --weights <RUN_DIR>/cplid_y11n_640/weights/best.pt

# 5. 批量缺陷巡检（目录内全部图像，输出 CSV/JSON/HTML 看板）
python3 inspect_insulator_batch.py \
  --images-dir <IMAGE_DIR> \
  --weights <RUN_DIR>/cplid_y11n_640/weights/best.pt \
  --out-dir demo/insulator_batch --imgsz 640 --conf 0.35
```

轨道 B 的完整数据切分、指标、限制与样例结果见 [`docs/CPLID_FINETUNE.md`](docs/CPLID_FINETUNE.md)。权重与完整 CPLID 数据集不入库，仓库仅保留 5 张绝缘子批量演示标注图与 3 张失败样例标注图；按脚本复现。

## 演示结果（真实运行，非手写）

样例：`demo/sample_road.jpg`（VisDrone2019-DET-val 的 1 张公开航拍图，1920×1080），走廊多边形见 `corridor.example.json`。

| 项 | 结果 |
|---|---|
| 命中事件 | 32（按演示 GSD=5 cm/px、8 m 缓冲区计算） |
| critical / warn / info | 4 / 3 / 25 |
| 最高分事件 | `car` 0.9023，位于走廊内，风险分 81.2（critical），距边界 0.0 m |
| 输出 | `demo/sample_road_annotated.jpg`、`demo/sample_road_report.json` |
| 单测 | 100/100 通过（规则 10 + 场景批处理 3 + 绝缘子规则 5 + CPLID 切分 2 + 绝缘子批处理 4 + 统一复核单 4 + 多帧时序 4 + 图像质量 6 + 集成融合 5 + HTTP 服务 18 + 复核台账 10 + 轨道 A 服务 13 + 服务基准 3 + ONNX 辅助 4 + 走廊评估 5 + 轨道 B 鲁棒性 4） |

说明：32 个事件是“所有进入走廊或缓冲区且高于阈值的目标”，不代表 32 起告警事故；分值用于排序复核，不替代人工判读。GSD 与 8 m 缓冲区是演示假设值，不是相机/飞行高度实测标定。

批量演示（3 张 VisDrone 公开航拍图，逐图配置演示走廊，**不是同一真实线路**）：

| 帧 | 严重 / 关注 / 提示 | 最高分事件 |
|---|---|---|
| frame_02999 | 4 / 3 / 25 | `car` 81.2 |
| frame_03499 | 3 / 7 / 12 | `car` 77.0 |
| frame_03999 | 2 / 3 / 25 | `car` 80.1 |
| 合计（84 事件） | **9 / 13 / 62** | 3 张图均含 critical 事件 |

批处理产物见 `demo/batch/`；看板截图 `demo/batch/dashboard_screenshot.png`。排序规则：最高等级 → critical 数量 → 最高分。逐图报告新增 `image_quality`（分辨率/清晰度/曝光指标与提示），演示 3 张均无质量告警。

![批处理巡检看板](demo/batch/dashboard_screenshot.png)

### 多帧时序聚合演示（3 帧平移裁剪序列）

`demo/sequence/` 由同一张 `sample_road.jpg` 平移裁剪出的 3 帧（`pan_0` / `pan_1` / `pan_2`，间隔 2 s，宽 1800 px，x 偏移 0/60/120 px）运行 `inspect_sequence.py` 生成，**仅用于验证跨帧关联与去重逻辑，不是真实飞行视频**：

| 项 | 结果 |
|---|---|
| 逐帧事件 | 145（50 / 47 / 48） |
| 聚合后 track | 60 条 |
| 跨帧持续 track | 47 条（持续 ≥2 帧） |
| 跨帧合并事件 | 85（逐帧事件 − track 数） |

![多帧时序聚合看板](demo/sequence/dashboard_screenshot.png)

### 轨道 B 批量演示（5 张 CPLID 验证图）

`demo/insulator_batch/` 是同一批处理入口在 CPLID 验证集上的 5 张样例（3 张含缺陷 + 2 张正常，非完整验证集）：3 张均判为 `critical`（最高 defect 置信度 0.88），2 张正常图无缺陷候选，5 张均检出绝缘子串。产物含逐图标注/JSON、`insulator_batch_summary.csv`、`insulator_batch_report.json` 与 HTML 看板。

![绝缘子缺陷批处理看板](demo/insulator_batch/dashboard_screenshot.png)

完整 CPLID 验证集 170 张的批量核对记录在 `docs/cplid_val_batch.json`：48/50 张缺陷图被标记、120 张正常图 0 张被标记；批处理共给出 49 个 defect 框（48 个 TP + 1 个 FP，来自图像 `018` 在 1 个真实缺陷框之外多出的候选框）。图像级结果与 `eval_cplid.py` 的运行点一致。

#### ONNX 导出与主机 CPU 延迟基准（轨道 B）

`export_cplid_onnx.py` 把 CPLID 权重导出为静态 `1×3×640×640` ONNX（opset 12，约 10.1 MB，权重文件不入库）；`benchmark_cplid_onnx.py` 用 `onnxruntime` 在主机 CPU 上测单张推理延迟（PIL RGB letterbox + conf 0.35 + NMS）。结果写入 `docs/cplid_onnx_bench.json`：

| 配置 | 线程 | 均值 | 中位数 | P95 | 单张吞吐 |
|---|---|---|---|---|---|
| 4 vCPU 主机（AMD EPYC 9Y24） | 1 | 80.75 ms | 80.80 ms | 82.53 ms | 12.4 FPS |
| 4 vCPU 主机（AMD EPYC 9Y24） | 4 | **59.53 ms** | 59.11 ms | 64.68 ms | 16.8 FPS |

- 输入尺寸 640，warmup 5 次、计时 30 次，batch=1；ONNX Runtime 1.32.0，ONNX 10.13 MB。
- 样例核对（6 张验证图）检测图级结果与 PyTorch 推理一致：`000/010/018/123` 各 1 个 defect 候选，`0071/0094` 无 defect 候选；静态 640×640 letterbox 与 PyTorch 默认矩形 letterbox 的置信度有小数级差异。
- **导出后精度核对**：`eval_cplid_onnx.py` 在同一 170 张验证集（319 个框）上用 Ultralytics val（batch=1，640 输入）评估 ONNX，结果写入 `docs/cplid_onnx_val.json`：

| 指标 | PyTorch（`docs/cplid_metrics.json`） | ONNX（全验证集） |
|---|---|---|
| mAP@50（all） | 0.9610 | **0.9616** |
| mAP@50-95（all） | 0.7088 | **0.7061** |
| Precision（all） | 0.9597 | 0.9569 |
| Recall（all） | 0.9477 | 0.9564 |
| defect mAP@50 | 0.978 | **0.9791** |
| defect mAP@50-95 | 0.6434 | **0.6435** |

  导出前后指标基本一致，说明 ONNX 转换没有破坏模型能力；`docs/cplid_metrics.json` 仍是主评估口径，ONNX 数值仅用于验证导出一致性，不当作新提升。
- **ONNX 批量运行点核对**：`verify_onnx_batch.py` 直接用 ONNX 权重跑 `inspect_insulator_batch.py`（170 张验证图、640、conf=0.35），并与 PyTorch 批量结果（`docs/cplid_val_batch.json`）对比，写入 `docs/cplid_onnx_val_batch.json`：缺陷图像级与 defect 框数与 PyTorch **完全一致**——48/50 缺陷图被标记、120 正常图 0 误报、49 个 defect 框 = 48 TP + 1 FP（`018` 多 1 框），漏检同为 `036/055`；仅绝缘子串总计数有 1 个差异（ONNX 289 vs PyTorch 288），不影响缺陷判定。
- **边界**：这是主机 CPU 延迟，不是 Jetson/瑞芯微等真实边缘设备实测，也未计入解码、存储、告警上报等端到端开销。

```bash
python3 export_cplid_onnx.py --weights <CPLID_BEST_PT> --out <ONNX_OUT>
python3 eval_cplid_onnx.py --onnx <ONNX_OUT> --data <DATA_YAML>
python3 verify_onnx_batch.py --onnx <ONNX_OUT> --images-dir <VAL_IMAGES_DIR> --labels-dir <VAL_LABELS_DIR>
python3 benchmark_cplid_onnx.py --onnx <ONNX_OUT> --images <VAL_IMAGES_DIR>
```

### 轨道 B 鲁棒性压力测试（9 种合成退化 × 170 张 CPLID val，实验评估）

`evaluate_insulator_robustness.py` 在完整 CPLID val（50 张缺陷图 + 120 张正常图）上固定 ONNX 运行点（640 输入、conf 0.35、critical_conf 0.50、NMS IoU 0.7），对图像施加 9 种可复现合成退化后逐张推理；缺陷框与 50 个 GT defect 框按 IoU 0.5 贪心匹配。结果写入 `docs/cplid_robustness.json`，在线页 `/powerline/robustness/`（静态自包含，无外链）。

| 条件 | 缺陷图召回 | 正常图误报 | 预测 defect 框 | 框 TP / FP / FN | 框 P / R / F1 |
|---|---:|---:|---:|---:|---:|
| clean（基线） | 48/50 · 0.960 | 0/120 | 49 | 48 / 1 / 2 | 0.980 / 0.960 / 0.970 |
| 亮度 ×0.65 | 49/50 · 0.980 | 0/120 | 50 | 49 / 1 / 1 | 0.980 / 0.980 / 0.980 |
| 亮度 ×1.35 | 48/50 · 0.960 | 0/120 | 48 | 48 / 0 / 2 | 1.000 / 0.960 / 0.980 |
| 对比度 ×0.60 | 47/50 · 0.940 | 0/120 | 47 | 47 / 0 / 3 | 1.000 / 0.940 / 0.969 |
| 高斯模糊 σ=1.0 | 49/50 · 0.980 | 0/120 | 50 | 49 / 1 / 1 | 0.980 / 0.980 / 0.980 |
| 高斯模糊 σ=2.0 | **46/50 · 0.920** | 0/120 | 46 | 46 / 0 / 4 | 1.000 / 0.920 / 0.958 |
| JPEG Q=30 | 48/50 · 0.960 | 0/120 | 51 | 48 / 3 / 2 | 0.941 / 0.960 / **0.951** |
| 降采样 0.5× 再放大 | 49/50 · 0.980 | 0/120 | 50 | 49 / 1 / 1 | 0.980 / 0.980 / 0.980 |
| 高斯噪声 σ=12 | 48/50 · 0.960 | 0/120 | 49 | 48 / 1 / 2 | 0.980 / 0.960 / 0.970 |

- clean 基线漏检 `036/055`、FP 来自 `018` 多 1 框，与 `docs/cplid_onnx_val_batch.json` 的运行点核对一致；`036` 几乎在所有扰动下仍被漏检，σ=2 模糊下额外漏检 `022/174/211`，JPEG Q30 下额外漏检 `164`、并新增 2 个 FP。
- 9 个条件下 120 张正常图均未出现任何 defect 候选（0 误报）；但样本量只有 50 张缺陷图，且部分退化（亮度下降、σ=1 模糊）在本批图上的召回反而略高，说明**不能从一次小样本测试外推“鲁棒性已达标”**，也不据此调大/调小运行点。
- 实测耗时（4 vCPU 主机 CPU，ONNX Runtime 单进程，包含读图/扰动生成/推理）：加载 0.16 s，9 个条件合计 120.4 s（噪声条件 33.0 s，其余每条件约 10–12 s）；仅记录，不作时延 SLA。
- **边界**：所有扰动都是同一批 CPLID 验证图上的合成图像退化，不是现场雨雾/反光/跨相机数据，也没有在扰动数据上微调；CPLID 缺陷含合成/扩增样本，不能代表现场泛化，所有结果仍要求人工复核。

```bash
python3 evaluate_insulator_robustness.py --onnx <CPLID_ONNX> --out docs/cplid_robustness.json
python3 build_insulator_robustness_report.py --report docs/cplid_robustness.json --out-dir demo/sortie_report/robustness
```

![轨道 B 绝缘子鲁棒性压力测试](demo/sortie_report/robustness/dashboard_screenshot.png)

## 统一复核单（两轨汇总演示）

`build_sortie_report.py` 不重新推理，只把两条轨道的 `batch_report.json` / `insulator_batch_report.json`（以及可选的 `sequence_report.json`）汇总成一份 HTML 复核单：顶部是两轨统计与多帧时序入口，下面是统一的 P1 复核队列（当前演示为 3 个走廊严重帧 + 3 个绝缘子缺陷候选图，共 6 条，带缩略图、问题、分数/置信度与原始 JSON 链接）。

```bash
python3 build_sortie_report.py \
  --corridor-report demo/batch/batch_report.json \
  --insulator-report demo/insulator_batch/insulator_batch_report.json \
  --sequence-report demo/sequence/sequence_report.json \
  --failure-gallery demo/failure_cases/index.html \
  --out-dir demo/sortie_report --name demo_sortie
```

页面支持在浏览器本地把每条标成待复核 / 已复核 / 存疑，按状态（全部 / 待复核 / 已复核 / 存疑）与轨道（全部 / 轨道 A / 轨道 B）组合筛选并导出复核 JSON；筛选只影响当前显示，导出仍包含全部 6 条；状态只保存在当前浏览器 localStorage，不写回服务器。

**导入本地服务台账**：工具栏提供“导入服务台账 JSON”与“示例服务台账”下载。示例文件 `demo/sortie_report/service_review_export.example.json` 是双轨服务 PT 权重的真实导出：3 张走廊样例批量（默认多边形、GSD 5.0、buffer 8.0，85 事件 → `svc-0001/0002/0003`）+ 绝缘子单图 `018.jpg`（2 defect → `svc-0004`）与 `0071.jpg`（0 defect → `svc-0005`），其中 `svc-0001` / `svc-0004` 标为已复核、`svc-0002` 标为存疑并写备注；导出台账 `items 5 / pending 2 / verified 2 / flagged 1 / corridor_items 3 / insulator_items 2 / critical 4`。页面导入时校验 `report_type == "service_review_ledger"` 与 `review_queue`，按 `track:id` 去重后追加 5 行（浅青底、缩略图列写“本地服务条目 / 无在线标注图”，来源列保留 `detail` 与备注），进度变为 `已复核 2 / 11 · 存疑 1`；重复导入提示“跳过 5 条”；非法 JSON 提示导入失败。导入后可继续筛选、改状态、重置和导出（导出每项新增 `origin: "service"`）。导入完全在浏览器 `FileReader` 内完成，不上传服务器、不写回服务台账。Playwright 本地实测：初始 6 行 → 导入 5 条 → 11 行、5 条 `data-origin="service"`，轨道 A 筛选可见 6 行（3 静态 + 3 导入），导出 11 项含 5 条 `origin=service`，重复导入 0 新增 / 跳过 5，非法文件报错且不改队列。

**注意**：两个演示批次来自不同公开数据集、不是同一次真实巡检；队列只是按两轨各自 0–100 输出做展示排序，不代表跨轨可比的现场风险，所有条目仍需人工复核。产物见 `demo/sortie_report/`。

![统一复核单](demo/sortie_report/dashboard_screenshot.png)

### 已知失败样例（CPLID 验证集）

不摆拍成功案例。`demo/failure_cases/` 把完整 170 张验证集批量核对里剩下的 3 个已知问题单独做成可点开页面：`036`、`055` 各 1 个 GT defect 框被漏检（模型 0 个 defect），`018` 真值 1 个框但模型输出 2 个（0.86 critical + 0.39 warn，统计为 1 个 FP）。图片在模型输出标注图上叠加青色 GT defect 框，便于直接看清错误位置；模型为 ONNX 权重（640、conf=0.35），缺陷运行点与 PyTorch 一致。复核单右上角与站点在线复核页均可进入该页。

```bash
python3 build_failure_gallery.py \
  --annotated-dir /tmp/cplid_onnx_batch/items \
  --labels-dir /path/to/cplid_yolo/labels/val \
  --out-dir demo/failure_cases
```

![已知失败样例](demo/failure_cases/dashboard_screenshot.png)

### 轨道 A 走廊代理评估（VisDrone val 泄漏审计）

轨道 A 之前只有 3 张演示图输出，没有可复现的验证集评估。补上评估时发现旧项目的划分问题：旧训练只用了 300 张公开 VisDrone 图像（`ds/images/train`），这 300 张本身来自完整 VisDrone val 548 张；旧验证 100 张（`ds/images/val`）也来自同一 548 张并参与模型选择。若直接拿完整 548 张报指标，300 张训练图会被当成“泛化”。因此 `evaluate_corridor.py` 按文件名把 548 张拆成 `train_seen` 300 / `legacy_val` 100 / `clean_holdout` 148，只把 **148 张既未训练也未用于旧验证的 clean_holdout** 作为主口径，其余切片只做泄漏对照。

评估协议：10 类 VisDrone 目标；预测阈值 conf 0.001、NMS IoU 0.7、max_det 300、imgsz 960；AP 用本仓库纯 numpy 实现的 class-aware 贪心匹配 + 101 点插值；工作点 conf 0.25 / IoU 0.5。走廊事件使用固定合成居中竖向带 `[[0.38,0.05],[0.62,0.05],[0.60,0.95],[0.40,0.95]]`，假设 GSD 5.0 cm/px、buffer 8.0 m（1920 宽下 160 px）——这是把几何规则链放到整批公开图像上的代理评估，不是真实线路或现场标定。真值事件由 GT 框以 confidence=1.0 送入同一套 `evaluate_detections` 规则得到，再按 class-aware IoU 0.5 与预测事件匹配。

| 切片（图像数） | 模型 | mAP50 | mAP50-95 | 工作点 P / R / F1 | 走廊事件 P / R / F1 | 事件 TP / FP / FN |
|---|---|---|---|---|---|---|
| **clean_holdout（148，主口径）** | PT | **0.2682** | **0.1552** | 0.583 / 0.436 / 0.499 | **0.613 / 0.426 / 0.503** | 2878 / 1818 / 3879 |
| clean_holdout（148，主口径） | ONNX | 0.2726 | 0.1585 | 0.581 / 0.440 / 0.501 | 0.609 / 0.431 / 0.505 | 2913 / 1871 / 3844 |
| legacy_val（100，旧验证/选型） | PT | 0.2716 | 0.1582 | 0.649 / 0.425 / 0.513 | 0.676 / 0.424 / 0.521 | 2136 / 1025 / 2901 |
| train_seen（300，旧训练泄漏对照） | PT | 0.3297 | 0.1990 | 0.653 / 0.463 / 0.542 | 0.677 / 0.465 / 0.551 | 6953 / 3309 / 8014 |
| all_images（548，含 300 训练重叠，仅对照） | PT | 0.3026 | 0.1795 | 0.634 / 0.449 / 0.526 | 0.660 / 0.447 / 0.533 | 11967 / 6152 / 14794 |
| all_images（548，仅对照） | ONNX | 0.3047 | 0.1818 | 0.628 / 0.454 / 0.527 | 0.652 / 0.452 / 0.534 | 12089 / 6445 / 14672 |

读法与边界：

- **泄漏会让结果明显偏乐观**：PT 的 mAP50 从 train_seen 0.3297（或全量 0.3026）降到 clean_holdout 0.2682，事件 F1 从 0.551 / 0.533 降到 0.503；ONNX 同样从 0.3315 / 0.3047 降到 0.2726。报告只把 148 张留出值当作可用指标。
- **旧记录差异**：旧项目 `evaluation_v31_metrics.json` 记录 mAP50 0.2992 / mAP50-95 0.1703（权重文件哈希与本仓库一致），与本仓库在 legacy_val 100 上重算的 0.2716 / 0.1582 有差距，在 all_images 548 上重算的 0.3026 / 0.1795 更接近；差距可能来自旧评估时的划分/Ultralytics 验证器细节。本报告以可复跑的 `evaluate_corridor.py` 口径为准，不把旧数字当同一口径。
- **PT vs ONNX**：clean_holdout 上 ONNX mAP50 高 0.0044、事件 F1 高 0.0022（P −0.0040 / R +0.0052），差距很小但不是数值等价；推理耗时本次 PT 批量 4 为 55.41 s（0.101 s/张），ONNX 逐张 108.05 s（0.197 s/张），批大小与实现不同，不能直接当延迟结论。
- **图像级指标几乎无区分度**：合成走廊 + 160 px 缓冲区覆盖每张图中央带，clean_holdout 148 张全部有 ≥1 个 GT 事件（无 GT 事件图像 0 张），所以“命中 148/148、清洁图误报 0/0”不说明问题，应看事件级 P/R/F1 与检测 mAP。
- **每类短板没有变**：clean_holdout AP50 最高是 car 0.7223，随后 pedestrian 0.3497 / motor 0.3486 / bus 0.3322；`bicycle` 0.0325、`awning-tricycle` 0.0686、`tricycle` 0.1972、`van` 0.2037 仍弱。没有用调阈值或换切片掩盖这些类。
- 评估脚本不加载 Ultralytics 验证器，纯指标函数在 `powerline_inspect/corridor_eval.py` 并由 5 项单测覆盖；结果写入 `docs/corridor_val_eval.json`，静态报告页为 `demo/sortie_report/eval/index.html`（线上 `/powerline/eval/`），可从复核单页头进入。

```bash
python3 evaluate_corridor.py \
  --images-dir /path/to/VisDrone_dataset/images/val \
  --labels-dir /path/to/VisDrone_dataset/labels/val \
  --train-images-dir /path/to/uav2/ds/images/train \
  --legacy-val-images-dir /path/to/uav2/ds/images/val \
  --weights /path/to/uav_y11n_960_v31_best.pt /path/to/uav_y11n_960_v31.onnx \
  --imgsz 960 --conf 0.001 --operating-conf 0.25 --iou 0.7 --event-iou 0.5 \
  --out docs/corridor_val_eval.json
python3 build_corridor_eval_report.py --report docs/corridor_val_eval.json --out-dir demo/sortie_report/eval
```

![轨道 A 走廊代理评估报告](demo/sortie_report/eval/dashboard_screenshot.png)

### 实验分支：2×2 重叠切片融合（不作为默认）

针对 `036/055` 小缺陷漏检与 `018` 多框，新增 `inspect_insulator_ensemble.py` 与 `powerline_inspect/ensemble.py`：每张图跑 1 次全图 + 4 次 2×2 重叠切片（candidate conf 0.05），切片 defect 仅在「至少 2 个切片高置信共识（平均支持置信度 ≥ 0.50）」或「全图同位置已有候选」时保留，再按 IoU 0.50 做 NMS 合并。

| 口径（同一 170 张 CPLID 验证集，conf 0.35） | 单次整图基线（默认） | 2×2 切片融合（overlap 0.30，实验） |
|---|---|---|
| 缺陷图检出 | 48 / 50 | 50 / 50 |
| 正常图误报 | 0 / 120 | 0 / 120 |
| defect 框（TP / FP） | 49（48 / 1，018 多 1 框） | 50（50 / 0） |

**但这不是可以拿来吹的 50/50**：配置和阈值是在同一验证集上选的，没有独立测试集；overlap 敏感性抽查显示 `036`、`055` 的检出在 overlap 0.20–0.40 之间会从 0 翻到 1（只有 0.30 同时检出，0.32 只找回 055，0.20/0.25/0.35/0.40 两者都漏），说明小缺陷检出对切片几何很脆弱。因此默认批量入口仍保留单次整图基线，融合只作为实验分支，`docs/cplid_ensemble_val.json` 同时记录指标与敏感性表；170 张批量墙钟 99.6 s（≈586 ms/张，含 5 次 ONNX 推理、融合与标注写入，4 vCPU 主机 CPU，非边缘设备）。

```bash
python3 inspect_insulator_ensemble.py \
  --images-dir /path/to/cplid_val_images \
  --weights /path/to/cplid_y11n_640.onnx \
  --out-dir /tmp/cplid_ensemble --imgsz 640 --conf 0.35 --tiles 2x2 --overlap 0.30
python3 eval_insulator_ensemble.py   # 复跑完整 val 与 overlap 敏感性，写入 docs/cplid_ensemble_val.json
```

### 本地 HTTP 推理服务（上传页 + 单图/ZIP 批量 + 双轨统一 + 复核台账）

`serve_insulator.py` 把轨道 B 权重包成本地可调用的服务：`GET /` 是单文件上传页，`POST /api/inspect` 接收图片二进制、返回 `review_id` / `summary` / `defect_events` / `insulator_events` / `image_quality` / 标注图 Base64 与 `human_review_required: true`；`POST /api/inspect_batch` 接收 ZIP（`application/zip`），在内存中按扩展名筛图并逐张推理（最多 50 张、ZIP ≤32 MB、解压总量 ≤128 MB），坏图记为失败项不中断整批，可选 `include_annotated=1` 返回标注图 ZIP Base64；`GET /health` 用于探活。下方复核台账通过 `GET /api/reviews`、`POST /api/reviews/{id}/status`（`pending` / `verified` / `flagged` + 可选备注 ≤200 字）与 `GET /api/reviews/export` 记录并导出复核状态；传 `--review-log <json>` 时每次变更原子写盘、重启恢复，默认只存内存。用标准库 `ThreadingHTTPServer` 实现，进程内加载一次权重并用锁串行推理；接口与错误码见 [`docs/API_SERVICE.md`](docs/API_SERVICE.md)。

```bash
python3 serve_insulator.py --weights /path/to/cplid_y11n_640.onnx --port 8000 \
  --review-log /tmp/powerline_review_ledger.json
curl -s -X POST -H 'Content-Type: image/jpeg' --data-binary @018.jpg \
  'http://127.0.0.1:8000/api/inspect?conf=0.35&name=018.jpg'
curl -s -X POST -H 'Content-Type: application/json' \
  -d '{"status":"verified","note":"人工复核确认缺陷候选"}' \
  http://127.0.0.1:8000/api/reviews/svc-0001/status
```

![本地推理服务上传页](docs/service_screenshot.png)

![本地推理服务复核台账](docs/service_review_screenshot.png)

![本地推理服务 ZIP 批量检测](docs/service_batch_screenshot.png)

本地用 ONNX 权重实测：`018.jpg` 返回 2 个 defect（1 critical + 1 warn）与 1 条 insulator，`036.jpg` 返回 0 defect，`0071.jpg` 正常图返回 0 defect，非图片字节返回 HTTP 400 `invalid_image`——与批量入口同口径，服务化没有改变模型行为。台账实测登记 4 条（018、036、0071 与浏览器再次上传 018），经 `curl` 与页面分别标记为已复核/存疑、重启后从 JSON 文件恢复，导出 `totals = items 4 / pending 2 / verified 1 / flagged 1 / with_defect 2 / critical 2 / normal 2`。ZIP 批量实测（3 张验证图 + `broken.jpg` 坏图 + 文本 + `__MACOSX` 条目）：`totals = images 4 / processed 3 / failed 1 / with_defect 1 / critical 1 / normal 2 / annotated_files 3`，`notes.txt` 与 `__MACOSX` 被跳过，坏图返回失败项，成功项 `0071 svc-0001 / 018 svc-0002 / 036 svc-0003` 登记台账；浏览器同一 ZIP 显示“完成：处理 3 / 4，失败 1，缺陷图 1，严重 1，正常 2”。

**双轨统一入口** `serve_inspection.py` 同时加载 `cplid_y11n_640.onnx`（轨道 B）与 `uav_y11n_960_v31_best.pt`（轨道 A），共用一份复核台账与 JSON 落盘文件。轨道 A 提供 `GET /corridor` 页面与 `POST /api/corridor/inspect`（JSON：`image_b64` + `corridor_polygon`，可选 `gsd_cm_per_px` / `buffer_m` / `buffer_ratio` / `conf` / `name`）。实测 `sample_road.jpg` + 默认多边形 + GSD=5.0 / buffer_m=8.0：32 事件（4 critical / 3 warn / 25 info）、`buffer_px=160`、`car 81.2`，与 `demo/sample_road_report.json` 完全一致；去掉 GSD 的归一化代理模式为 34 事件（4/5/25）、`edge_distance_m=null`，差异只是缓冲区几何不同。共享台账实测 2 条走廊 + 1 条绝缘子：`items 3 / pending 2 / verified 1 / corridor_items 2 / insulator_items 1 / with_defect 1 / corridor_with_target 2 / critical 3`，`svc-0001` 标记复核后导出 `source.tracks` 同时含两条权重。

![轨道 A 走廊外部隐患上传页](docs/service_corridor_screenshot.png)

轨道 A 还提供 `POST /api/corridor/inspect_batch`：请求体为 ZIP，查询参数带 `corridor_polygon`（URL 编码 JSON）与 `gsd_cm_per_px` / `buffer_m` / `buffer_ratio` / `conf` / `include_annotated`，所有帧共用同一走廊多边形与缓冲参数，坏图记失败项不中断整批。实测 3 张 1920×1080 样例 + `broken.jpg` 坏图 + 文本 + `__MACOSX` 条目（1,342,287 字节，默认多边形，GSD 5.0 / buffer_m 8.0）：`totals = images 4 / processed 3 / failed 1 / with_target 3 / critical 3 / events 85 / events_critical 10 / events_warn 10 / events_info 65 / annotated_files 3`，`broken.jpg` 为 `invalid_image`，标注图 ZIP 含 3 张；台账登记 3 条走廊条目。`sample_road.jpg` 32 事件（4/3/25）与单图一致，`sample_road_c.jpg` 30 事件与自身多边形批量演示一致；`sample_road_b.jpg` 23 事件（4/4/15），而既有批量演示用其自身多边形为 22 事件（3/7/12），差异来自共享多边形而非模型或阈值。逐图多边形不同时可在 ZIP 根目录放 `corridor_manifest.json`（兼容离线 `inspect_batch.py` 的 items 格式）；`manifest` 未匹配到的图片名会忽略并计数，单图配置非法只记该图失败。

![轨道 A 走廊 ZIP 批量检测](docs/service_corridor_batch_screenshot.png)

把 `demo/batch_manifest.json` 改名为 `corridor_manifest.json` 放在 ZIP 根目录、与三张样例图一起上传且不传任何查询参数：`manifest = used true / entries 3 / matched 3 / unknown []`，`totals = images 3 / processed 3 / failed 0 / events 84（9/13/62）/ annotated_files 3`；逐图 `sample_road.jpg` 32 事件（4/3/25）、`sample_road_b.jpg` 22 事件（3/7/12）、`sample_road_c.jpg` 30 事件（2/3/25），与离线 `demo/batch/batch_report.json` 的事件数、分级与逐图多边形完全一致；共享查询多边形时 `sample_road_b` 为 23 事件（4/4/15），差异来自几何而非模型。

![轨道 A 走廊 ZIP 逐图 manifest 批量](docs/service_corridor_manifest_screenshot.png)

**轨道 A 可选 ONNX 路径**：`load_model` 自动识别 `.onnx`，通过 `powerline_inspect/onnx_model.py` 做 letterbox 预处理、YOLO11 输出解码与分类别 NMS，`serve_inspection.py --corridor-weights .../uav_y11n_960_v31.onnx` 可启动（轨道 A 推理不再需要 PyTorch/Ultralytics）。`verify_corridor_onnx.py` 在 3 张演示图上与 `.pt` 对照：检测框 106 vs 110、同类 IoU≥0.5 匹配 94（平均 IoU 0.94）、PyTorch 独有 12 / ONNX 独有 16、走廊事件 84 vs 88（32→34、22→24、30→30）；端到端推理中位 95.0 ms vs 133.8 ms（15 样本、主机 CPU）——ONNX 在本机没有更快，且与 PyTorch 不是数值等价，只作为可选的无 PyTorch 部署路径。用 ONNX 权重启动统一服务实测 `sample_road.jpg` 为 34 事件（4/5/25），三张样例 ZIP 批量为 92 事件（10/14/68）。见 `docs/corridor_onnx_verify.json`。

**延迟/并发基准**：`benchmark_service.py` 对运行中的双轨服务各预热 1 次后，按 1/2/4 并发各发 8 个单图请求（走廊 `sample_road.jpg` 479 KB、绝缘子 `018.jpg` 196 KB，4 vCPU 主机 CPU，客户端与服务同机），全部 HTTP 200、0 错误：走廊 p50/p95 为 201.8/259.0 → 302.7/394.4 → 454.5/598.5 ms、rps 4.63 → 6.36 → 7.54；绝缘子 p50/p95 为 80.0/128.6 → 131.2/237.2 → 215.1/386.4 ms、rps 10.90 → 12.95 → 13.57。服务用线程锁串行调用预测器，HTTP/编解码在锁外，因此并发只带来有限吞吐提升和明显排队延迟；每档 8 个请求、单次运行且两次实测有波动（5 请求/档时走廊 c=1 p50 150.2 ms），只作量级参考，不是 SLA 或边缘设备数据。结果见 `docs/service_bench.json`。

该服务仅作本地演示与接口验证，不做鉴权、HTTPS、限流、并发队列或多用户工单，不是生产部署；单测用假预测器覆盖 HTTP 服务 18 项、复核台账 10 项、轨道 A 服务 13 项、服务基准 3 项、ONNX 辅助 4 项与轨道 B 鲁棒性 4 项，不依赖权重。

### 复核状态回写（`POST /api/reviews/import` + `apply_review_export.py`）

统一复核单导出的 `review_state_*.json` 可以通过两种方式回写本地服务台账：

- **上传页按钮**：本地服务“服务端复核台账”面板新增“导入复核 JSON”；选择文件后浏览器调用 `POST /api/reviews/import`，状态区显示“导入完成：匹配 N 条（变更 C，未知 U，无效 I）”并刷新台账。服务端只更新已存在条目（按 `track+id` 匹配；未提供 track 时仅在 id 唯一时匹配），未知/非法条目只计数跳过；状态和备注都未变化的条目幂等计为 `unchanged`。浏览器导出的复核 JSON 不含备注时保留服务端原备注，显式传 `note` 时按 ≤200 字校验覆盖。
- **离线脚本**：`apply_review_export.py` 把浏览器复核 JSON 合并进 `GET /api/reviews/export` 保存的服务导出 JSON，重算 `totals` 并写入 `review_import` 摘要，输出仍保持 `service_review_ledger` 结构。

实测（ONNX 单轨、3 条台账 `018/0071/036`，给 `svc-0001` 先写备注“人工备注：疑似破损”）：导入含 `svc-0001 verified`、`svc-0002 flagged`、`svc-9999 flagged` 的浏览器导出文件，页面显示“导入完成：匹配 2 条（变更 2，未知 1，无效 0）”，台账变为 `共 3 条 · 待复核 1 · 已复核 1 · 存疑 1`，`svc-0001` 备注保留；重复导入同一文件 `changed=0`；离线 CLI 合并同一文件得到相同 totals。HTTP 请求上限 262144 字节，错误码覆盖 415/411/413/400。**边界**：仍无鉴权、多用户、审计日志或并发写协调，仅用于本地演示的状态回写，不创建新条目、不修改图片/分数，不是正式工单系统。

```bash
python3 apply_review_export.py \
  --service-export service_review_export.json \
  --review-export review_state_demo_sortie.json \
  --out service_review_export.updated.json
```

![上传页导入复核 JSON 回写服务台账](docs/service_review_import_screenshot.png)

## 风险规则（v0.1，确定性）

基础分：`score = 100 × class_weight × confidence × proximity`

- `proximity`：目标中心在走廊内为 `1.0`；在走廊外按到边界距离线性衰减。未提供 GSD 时，缓冲区宽度为图像宽度的 `12%`（归一化代理）；提供 `gsd_cm_per_px` 时，按 `buffer_m × 100 / gsd_cm_per_px` 换算为像素缓冲区，并在每个事件里输出 `edge_distance_m`。目标半个短边可抵扣边界距离，避免大车中心在界外但车身已压线的漏报。
- 阈值：`score ≥ 70` → `critical`；`40 ≤ score < 70` → `warn`；其余命中 → `info`。
- 默认只评估 `confidence ≥ 0.25`，并忽略未在权重表中的类别（例如不会把“insulator”当成可评估类别）。
- 权重：`truck/bus 1.00`、`car 0.90`、`van 0.85`、`tricycle/awning-tricycle 0.80`、`motor 0.75`、`pedestrian 0.65`、`people 0.60`、`bicycle 0.40`。

`gsd_cm_per_px` 支持写在 `corridor.example.json`、批处理 manifest 条目，或通过 `--gsd-cm-per-px` 传入；`buffer_m` 同理。演示配置里的 `5.0 cm/px + 8 m` 只是假设值，用来展示米制模式；真实使用必须由相机参数/飞行高度标定 GSD，并在报告里保留标定来源。`gsd_cm_per_px` 未提供时，报告里 `edge_distance_m` 为 `null`，不会伪造米制距离。

权重与阈值是**工程初始值**，不是从事故数据学出来的；真实线路落地前需用现场告警复核结果重新校准。

## 复用底座的真实指标（不是本仓库重新训练所得）

来自旧 UAV 项目同口径评测，供面试/评审追溯：

| 指标 | v3.1 @ 960 |
|---|---|
| mAP@50 | 0.2992 |
| mAP@50-95 | 0.1703 |
| Precision | 0.4107 |
| Recall | 0.3240 |
| 验证集 | 100 张 / 6,658 框（小样本，泛化有限） |
| ONNX CPU 延迟（960） | 均值 88.8 ms / p50 88.4 ms |
| ONNX CPU 延迟（640） | 均值 43.8 ms / p50 43.7 ms |

分类别看，`car` mAP50 约 0.51，`bus` 0.23，`truck` 0.14，`bicycle` 0.027；小目标与自行车仍是短板。这些数字**只说明 VisDrone 交通目标检测能力**，不能外推为电力缺陷检测精度。

## 目录结构

```
powerline-inspection/
├── inspect_image.py              # 轨道 A：单图走廊隐患入口
├── inspect_batch.py              # 轨道 A：批量巡检入口（权重只加载一次）
├── prepare_cplid.py              # 轨道 B：CPLID VOC → YOLO + 分层切分
├── train_cplid.py                # 轨道 B：YOLO11n 微调
├── eval_cplid.py                 # 轨道 B：指标 + 缺陷运行点评测
├── sweep_cplid.py                # 轨道 B：imgsz × conf 全验证集扫描
├── inspect_insulator.py          # 轨道 B：绝缘子/缺陷单图巡检（默认 conf 0.35）
├── inspect_insulator_batch.py    # 轨道 B：绝缘子缺陷批量巡检与看板
├── inspect_sequence.py           # 轨道 A：多帧时序聚合（IoU/中心距关联）
├── build_sortie_report.py        # 两轨批处理结果汇总为统一复核单（不重新推理）
├── build_failure_gallery.py      # CPLID 已知失败样例页（叠加 GT 框）
├── evaluate_corridor.py          # 轨道 A：VisDrone val 检测 mAP + 走廊事件评估（含训练泄漏审计切片）
├── build_corridor_eval_report.py # 把 docs/corridor_val_eval.json 生成为自包含评估报告页
├── inspect_insulator_ensemble.py # 轨道 B：全图 + 2×2 重叠切片融合巡检（实验分支）
├── eval_insulator_ensemble.py    # 轨道 B：完整 val 融合核对 + overlap 敏感性
├── serve_insulator.py            # 轨道 B：本地 HTTP 推理服务（上传页 + 单图/ZIP 批量 + 复核台账）
├── serve_inspection.py           # 双轨统一 HTTP 服务（轨道 A 走廊 + 轨道 B 绝缘子，共享台账）
├── benchmark_service.py          # 运行中服务的客户端视角延迟/并发基准（输出 docs/service_bench.json）
├── verify_corridor_onnx.py       # 轨道 A：PyTorch vs ONNX 演示图框匹配、规则事件与延迟对照
├── export_cplid_onnx.py          # 轨道 B：导出静态 640 ONNX
├── eval_cplid_onnx.py            # 轨道 B：ONNX 全验证集精度核对
├── verify_onnx_batch.py          # 轨道 B：ONNX 完整验证集批量运行点核对
├── benchmark_cplid_onnx.py       # 轨道 B：ONNX 主机 CPU 延迟基准
├── evaluate_insulator_robustness.py  # 轨道 B：合成退化鲁棒性评估（170 张 × 9 条件）
├── build_insulator_robustness_report.py  # 轨道 B：鲁棒性自包含报告页生成
├── apply_review_export.py        # 离线把统一复核单导出 JSON 合并回服务台账导出
├── corridor.example.json         # 演示走廊多边形（含假设 GSD）
├── demo/
│   ├── sample_road*.jpg          # VisDrone 公开样例（学术用途）
│   ├── batch_manifest.json       # 三图批处理 manifest（逐图走廊/GSD）
│   ├── sample_road_annotated.jpg # 单图演示输出
│   ├── sample_road_report.json
│   ├── batch/                    # 轨道 A 批处理输出：items/ + CSV + JSON + HTML 看板
│   ├── insulator_batch/          # 轨道 B 批量演示：5 张 CPLID 验证图 + 看板
│   ├── sequence_frames/          # 单图平移裁剪的 3 帧演示序列
│   ├── sequence_manifest.json    # 多帧用例（含逐帧走廊/时间戳）
│   ├── sequence/                 # 多帧时序聚合输出 + 时间线看板
│   ├── failure_cases/            # 036/055 漏检、018 多框的 GT 叠加图与页面
│   └── sortie_report/            # 两轨汇总的统一复核单（HTML + JSON + 截图）
│       ├── eval/                 # 轨道 A 评估报告页 + corridor_val_eval.json + 截图
│       └── robustness/           # 轨道 B 鲁棒性报告页 + cplid_robustness.json + 截图
├── powerline_inspect/
│   ├── rules.py                  # 走廊外部隐患确定性分级规则
│   ├── corridor_eval.py          # 轨道 A 评估纯函数：标签解析、贪心匹配、101 点 AP、走廊事件匹配
│   ├── robustness.py             # 轨道 B 鲁棒性：确定性合成退化、图像/缺陷框指标汇总
│   ├── inference.py              # 推理、标注与单图报告（支持复用模型；.onnx 自动走 OnnxYoloModel）
│   ├── onnx_model.py             # 轻量 YOLO11 ONNX Runtime 封装（letterbox/解码/分类别 NMS）
│   ├── batch.py                  # 轨道 A 批处理汇总、CSV 与 HTML 看板渲染
│   ├── insulator.py              # 绝缘子/缺陷报告规则
│   ├── insulator_batch.py        # 轨道 B 批处理汇总、CSV 与 HTML 看板渲染
│   ├── sequence.py               # 多帧事件关联、track 汇总与时间线 HTML
│   ├── service.py                # 本地 HTTP 服务与上传页（单图 + ZIP 批量，标准库）
│   ├── corridor_service.py       # 轨道 A 走廊 JSON 接口、标注与上传页（复用确定性规则）
│   ├── review_ledger.py          # 服务端复核台账（内存 + 可选 JSON 原子落盘）
│   ├── service_bench.py          # 服务基准：最近秩百分位、请求体构造、并发统计
│   └── sortie.py                 # 统一复核队列、汇总 JSON 与 HTML 渲染
├── scripts/
│   ├── rebuild_demos.sh          # 一键重建演示产物与评估/鲁棒性页（需本地权重）
│   └── check_demo_artifacts.py   # 校验演示 JSON / 本地链接 / 一页纸（CI 运行）
├── tests/                        # 100 项单测（无需加载权重）
└── docs/
    ├── MODEL_CARD.md             # 轨道 A 适用范围、指标与失败模式
    ├── CPLID_FINETUNE.md         # 轨道 B 数据、训练配置、指标与限制
    ├── cplid_metrics.json        # 轨道 B 原始评测指标（conf=0.25）
    ├── cplid_sweep.json          # 轨道 B 运行点扫描（640/960 × conf）
    ├── cplid_val_batch.json      # 轨道 B 170 张验证集批量巡检核对
    ├── cplid_onnx_val.json       # 轨道 B ONNX 全验证集精度核对
    ├── cplid_onnx_val_batch.json # 轨道 B ONNX 170 张批量运行点核对
    ├── cplid_robustness.json     # 轨道 B 9 种合成退化 × 170 张鲁棒性压力测试
    ├── service_review_import_screenshot.png # 上传页导入复核 JSON 回写台账实测截图
    ├── service_review_filter_screenshot.png # 上传页台账筛选与 CSV 导出入口实测截图
    ├── cplid_onnx_bench.json     # 轨道 B ONNX 主机 CPU 延迟基准
    ├── cplid_onnx_export.json    # 轨道 B ONNX 导出元信息
    ├── service_bench.json        # 双轨服务 1/2/4 并发延迟与吞吐实测（4 vCPU 主机 CPU）
    ├── corridor_onnx_verify.json # 轨道 A PyTorch vs ONNX 演示图框匹配/事件/延迟对照
    ├── one-pager-zh.html         # 一页纸简介源文件
    ├── powerline-inspection-one-pager.pdf  # 一页纸简介（1 页 A4）
    └── INTERVIEW_AND_DEMO_KIT.md # 面试/演示讲解包
```

## 从 MVP 到真实电力巡检还差什么

1. **现场数据**：轨道 B 已接入 CPLID 公开绝缘子/缺陷数据，但仍缺真实线路走廊/杆塔通道数据与现场缺陷复核集；VisDrone 只能做外部隐患代理验证。
2. **几何标定**：已支持调用方提供 GSD 换算米制缓冲区与 `edge_distance_m`；仍需相机内外参、飞行高度/航线数据与杆塔台账，把归一化多边形换成真实地理坐标并校验 GSD 误差。
3. **小目标与切片**：沿用旧项目结论（960 优于 640，切片并非越细越好），再针对绝缘子、销钉等极小目标做切线与时序融合。
4. **告警闭环**：已提供多帧时序聚合演示（关联/去重）、统一复核单与本地服务端复核台账（单进程 JSON 落盘/导出）；仍缺真实飞行视频评测、多用户鉴权/数据库与正式工单流转。
5. **现场校准**：用真实告警复核数据校准类别权重和阈值，并报告漏报/误报与置信区间。

## 许可与数据归属

- 代码为本项目原创；默认未附 LICENSE，如需开源发布再由作者选定。
- 底座权重来自 Ultralytics YOLO11（AGPL-3.0）；演示数据来自 VisDrone2019-DET（学术用途），仅用于可复现实验演示。