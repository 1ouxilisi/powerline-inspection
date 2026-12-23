# 轨道 B · CPLID 绝缘子 / 缺陷检测微调记录

**状态：已在真实公开电力数据集上完成 YOLO11n 微调、评测与批量巡检看板**（2026-12-23，4 vCPU CPU，6 轮）

这条线与“走廊外部隐患代理”不同：这里直接检测电力设备本体类别 `insulator`（绝缘子串）与 `defect`（绝缘子缺陷候选），使用公开的 CPLID 数据，不再拿 VisDrone 交通类冒充电力缺陷。

## 1. 数据集

- 来源：**CPLID（Chinese Power Line Insulator Dataset）**
  `https://github.com/InsulatorData/InsulatorDataSet`
  论文：Tao et al., *Detection of Power Line Insulator Defects Using Aerial Images Analyzed With Convolutional Neural Networks*, IEEE TSMC: Systems, 2018.
- 内容：`Normal_Insulators` 600 张（仅 `insulator` 框）；`Defective_Insulators` 248 张（`insulator` + `defect` 框）。
- **重要说明**：CPLID 的 248 张缺陷图像中有一部分是通过分割+背景合成扩增的（README 原文：synthetic defective insulator images）；它不是纯现场自然缺陷分布，所以下面的高分不能直接当现场泛化精度。

## 2. 切分（脚本可复现）

`python3 prepare_cplid.py --cplid-root <CPLID> --out-dir <YOLO_DIR> --val-ratio 0.2 --seed 42`

| 项 | train | val |
|---|---|---|
| 图像总数 | 678 | 170 |
| 正常图（normal） | 480 | 120 |
| 含缺陷图（defect） | 198 | 50 |
| `insulator` 框 | 1,052 | 269 |
| `defect` 框 | 198 | 50 |

按 normal / defect 分层随机切分（seed 42），保证验证集含 50 张缺陷图；标签从 VOC XML 转为 YOLO 归一化格式，缺陷图的 `labels/insulator/*.xml` 与 `labels/defect/*.xml` 合并。

## 3. 训练配置

| 项 | 值 |
|---|---|
| 基座 | YOLO11n（COCO 预训练，`yolo11n.pt`） |
| 输入 | 640×640 |
| batch | 8 |
| epochs | 6 |
| 优化器 | Ultralytics auto → AdamW（lr≈0.00167 起步，余弦退火） |
| 设备 | CPU，4 vCPU（无 GPU） |
| 训练耗时 | 848.5 秒（约 14 分钟） |
| mosaic 关闭 | 最后 1 轮（`close_mosaic=1`） |
| 其他 | `cache=ram`（日志提示可能带来非确定性，严格复现可改 `--cache disk`） |

命令：

```bash
python3 train_cplid.py \
  --data <YOLO_DIR>/data.yaml \
  --weights yolo11n.pt \
  --epochs 6 --imgsz 640 --batch 8 --workers 2 --device cpu \
  --project <RUN_DIR> --name cplid_y11n_640 --cache ram
```

## 4. 验证集指标（170 张，同口径 Ultralytics val）

| 指标 | 数值 |
|---|---|
| Precision（all） | 0.9597 |
| Recall（all） | 0.9477 |
| mAP@50（all） | **0.9610** |
| mAP@50-95（all） | **0.7088** |

| 类别 | P | R | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| insulator | 0.923 | 0.955 | 0.944 | 0.7742 |
| defect | 0.996 | 0.940 | 0.978 | 0.6434 |

原始 JSON 见 `docs/cplid_metrics.json`；完整逐轮 `results.csv` 在训练目录（未入库）。

### 运行点扫描（全部 170 张验证图，IoU=0.5；脚本：`sweep_cplid.py`）

`sweep_cplid.py` 在 640/960 两个输入尺寸和 5 个 conf 阈值上各跑了一遍全验证集（50 个 defect 框），并同时统计正常图上的误报。原始数据见 `docs/cplid_sweep.json`。

| imgsz | conf | 缺陷图级召回 | defect 框 P | defect 框 R | FP 框 | 含 FP 的图像 |
|---|---|---|---|---|---|---|
| 640 | 0.10 | 49/50 = 0.980 | 0.803 | 0.980 | 12 | 7 |
| 640 | 0.15 | 48/50 = 0.960 | 0.873 | 0.960 | 7 | 5 |
| 640 | 0.25 | 48/50 = 0.960 | 0.960 | 0.960 | 2 | 2 |
| **640** | **0.35（默认推荐）** | **48/50 = 0.960** | **0.980** | **0.960** | **1** | **1** |
| 640 | 0.50 | 47/50 = 0.940 | 1.000 | 0.940 | 0 | 0 |
| 960 | 0.25 | 48/50 = 0.960 | 0.800 | 0.960 | 12 | 12 |
| 960 | 0.35 | 47/50 = 0.940 | 0.940 | 0.940 | 3 | 3 |

**结论**：同一权重下，把输入从 640 提到 960 没有提高缺陷召回，反而增加误报（例如 conf=0.25 时 FP 从 2 增到 12）。因此本模型默认运行点设为 **imgsz=640、conf=0.35**：召回保持 48/50，误报从 2 个降到 1 个；如果要求零误报可把 conf 提到 0.50（代价是少检出 1 张）。

注意：这些统计只在 CPLID 验证集（50 张缺陷图 + 120 张正常图）上；不能外推到未见的线路、相机、光照或真实自然缺陷。`docs/cplid_metrics.json` 记录的是初始 conf=0.25 的 Ultralytics 指标与运行点，运行点扫描单独记录在 `docs/cplid_sweep.json`。

## 5. 推理脚本与本地样例

`inspect_insulator.py` 加载微调权重，输出 `*_annotated.jpg`（绿色 `insulator`，红色 `defect`）与 `*_report.json`（缺陷候选为 `critical` 当 conf≥0.50，否则 `warn`；无缺陷时 `max_level=none`）。

本地实测（2 张验证图，结果未入库）：

- 缺陷图 `123.jpg`：检出 1 个 `insulator`（0.86）+ 1 个 `defect`（0.88，`critical`）——缺口中的缺陷候选框与标注位置一致。
- 正常图 `0071.jpg`：检出 1 个 `insulator`，无 `defect`（`none`）。

命令：

```bash
python3 inspect_insulator.py \
  --image <IMAGE> \
  --weights <CPLID_BEST_PT> \
  --out-dir <OUT_DIR> --imgsz 640 --conf 0.35
```

ONNX 路径复核：`python3 eval_cplid_onnx.py --onnx <ONNX> --data <DATA_YAML>`；主机 CPU 延迟基准见 `python3 benchmark_cplid_onnx.py --onnx <ONNX> --images <VAL_DIR>`。

### 批量巡检与看板

`inspect_insulator_batch.py` 一次加载权重处理一个图像目录，输出逐图标注/JSON、`insulator_batch_summary.csv`、`insulator_batch_report.json` 和 `index.html` 看板；排序按最高等级 → 缺陷数 → 最高缺陷置信度。仓库中的 `demo/insulator_batch/` 是 5 张验证图的演示（3 张含缺陷均判 `critical`，2 张正常图无缺陷候选，5 张均检出绝缘子串）。

```bash
python3 inspect_insulator_batch.py \
  --images-dir <IMAGE_DIR> \
  --weights <CPLID_BEST_PT> \
  --out-dir demo/insulator_batch --imgsz 640 --conf 0.35
```

在完整验证集 170 张上的批量核对（`docs/cplid_val_batch.json`）：170 张处理完成；48/50 张缺陷图被标记，120 张正常图 0 张被标记；共输出 49 个 defect 框（48 TP + 1 FP，`018.jpg` 真实 1 个缺陷框但模型给出 2 个候选框）。图像级结果与上方运行点扫描一致，说明批量入口没有改变单图判定口径。
批量入口（以及轨道 A 的单图/批处理）在推理前增加确定性的图像质量检查：短边分辨率、拉普拉斯清晰度方差与平均亮度/暗亮像素占比，结果写入逐图 `image_quality` 并在看板标记“质量提示”。阈值为工程初值（短边 480 px、清晰度 50、平均亮度 35/220），仅提示人工优先查看、不拦截流程；当前 5 张演示图和 170 张 ONNX 批量验证图均无质量告警，阈值尚未按现场数据校准。

### ONNX 导出与主机 CPU 延迟基准

`export_cplid_onnx.py` 导出静态 `1×3×640×640` ONNX（opset 12，10.13 MB）；`benchmark_cplid_onnx.py` 用 onnxruntime 1.32.0 在 4 vCPU 主机（AMD EPYC 9Y24）上以 640 输入、conf=0.35、class-agnostic NMS（IoU 0.45）测 batch=1 单张延迟（warmup 5 次、计时 30 次）。原始结果：`docs/cplid_onnx_bench.json`。

| 线程 | 均值 | 中位数 | P95 | 单张吞吐 |
|---|---|---|---|---|
| 1 | 80.75 ms | 80.80 ms | 82.53 ms | 12.4 FPS |
| 4 | **59.53 ms** | 59.11 ms | 64.68 ms | 16.8 FPS |

6 张验证图（`000/010/018/0071/0094/123`）的图级核对与 PyTorch 一致：`000/010/018/123` 各 1 个 defect 候选，`0071/0094` 无 defect。静态 640×640 letterbox 与 PyTorch 默认矩形 letterbox 存在小数级置信度差异。

**导出后精度核对**：`eval_cplid_onnx.py` 用 Ultralytics val（batch=1，640 输入）在同一 170 张验证集 / 319 个框上评估 ONNX（`docs/cplid_onnx_val.json`）：

| 指标 | PyTorch（`cplid_metrics.json`） | ONNX（全验证集） |
|---|---|---|
| mAP@50（all） | 0.9610 | **0.9616** |
| mAP@50-95（all） | 0.7088 | **0.7061** |
| Precision / Recall（all） | 0.9597 / 0.9477 | 0.9569 / 0.9564 |
| defect mAP@50 / mAP@50-95 | 0.978 / 0.6434 | **0.9791 / 0.6435** |

结论：导出前后指标基本一致，ONNX 转换未破坏模型能力；正式指标仍以 `docs/cplid_metrics.json` 为准，ONNX 数字只用于验证导出一致性，不当作新提升。

**ONNX 批量运行点核对**：`verify_onnx_batch.py` 直接用 ONNX 权重跑 `inspect_insulator_batch.py`（170 张、640、conf=0.35），并与 PyTorch 的 `docs/cplid_val_batch.json` 对比，结果见 `docs/cplid_onnx_val_batch.json`：48/50 缺陷图被标记（漏检仍为 `036/055`）、120 张正常图 0 误报、49 个 defect 框 = 48 TP + 1 FP（`018` 多 1 框），与 PyTorch 缺陷运行点完全一致；仅绝缘子串计数 ONNX 289 vs PyTorch 288，不影响缺陷判定。ONNX 的 170 张标注图不写入仓库。

**边界**：这是主机 CPU 延迟，不是 Jetson/瑞芯微等真实边缘设备实测，也未计入图像解码、存储和告警上报；不能对外称“边缘端 60 ms 已部署”。

### 合成扰动鲁棒性压力测试（实验评估）

`evaluate_insulator_robustness.py` 在同一批 170 张 CPLID val（50 缺陷图 + 120 正常图）上固定 ONNX 运行点（640 输入、conf 0.35、critical_conf 0.50、NMS IoU 0.7），施加 9 种确定性合成退化（亮度 ×0.65/×1.35、对比度 ×0.60、高斯模糊 σ=1.0/2.0、JPEG Q30、0.5× 降采样再放大、σ=12 高斯噪声）后逐张推理；结果见 `docs/cplid_robustness.json`，在线报告页 `https://1ouxilisi.github.io/powerline/robustness/`。缺陷框与 50 个 GT defect 框做 IoU 0.5 贪心匹配。

| 条件 | 缺陷图召回 | 正常图误报 | 预测 defect 框 | 框 TP / FP / FN | 框 F1 |
|---|---:|---:|---:|---:|---:|
| clean | 48/50 | 0/120 | 49 | 48 / 1 / 2 | 0.970 |
| 亮度 ×0.65 / ×1.35 | 49/50 / 48/50 | 0/120 / 0/120 | 50 / 48 | 49/1/1 / 48/0/2 | 0.980 / 0.980 |
| 对比度 ×0.60 | 47/50 | 0/120 | 47 | 47 / 0 / 3 | 0.969 |
| 高斯模糊 σ=1.0 / σ=2.0 | 49/50 / **46/50** | 0/120 / 0/120 | 50 / 46 | 49/1/1 / 46/0/4 | 0.980 / 0.958 |
| JPEG Q30 | 48/50 | 0/120 | 51 | 48 / 3 / 2 | **0.951** |
| 降采样 0.5× 再放大 | 49/50 | 0/120 | 50 | 49 / 1 / 1 | 0.980 |
| 高斯噪声 σ=12 | 48/50 | 0/120 | 49 | 48 / 1 / 2 | 0.970 |

- 最差召回是 σ=2 模糊 46/50（漏检 `022/036/174/211`，`036` 在多数退化下仍漏检）；最差框 F1 是 JPEG Q30 0.951（多出 2 个 FP，漏检 `036/164`）；所有退化下正常图仍是 0 误报。部分退化（压暗、σ=1 模糊、降采样）召回略高于 clean，说明这批 50 张缺陷图上的波动不足以证明“鲁棒性达标”，不据此调参。
- 耗时 4 vCPU 主机 CPU ONNX Runtime 单进程：加载 0.16 s，9 条件合计 120.4 s（含读图、扰动生成与推理；噪声条件 33.0 s）。**边界**：合成退化 + 同一批 CPLID 验证图 + 缺陷含合成样本，不是现场雨雾/反光/跨相机测试，也不是鲁棒性训练或生产验收。

```bash
python3 evaluate_insulator_robustness.py --onnx <CPLID_ONNX> --out docs/cplid_robustness.json
python3 build_insulator_robustness_report.py --report docs/cplid_robustness.json --out-dir demo/sortie_report/robustness
```

### 已知失败样例页

`build_failure_gallery.py` 从完整验证集 ONNX 批量输出中抽取 3 个已知问题生成可复核页面（`demo/failure_cases/`）：`036`、`055` 漏检（真值 1 个 defect 框、模型 0 个），`018` 多框（真值 1 个、模型 2 个：0.86 critical + 0.39 warn）；在模型标注图上叠加青色 GT defect 框。说明小目标缺陷在 640 分辨率下仍会漏检，同一缺陷附近也可能重复出框；下一步可评估更高分辨率切片或难例重采样，但当前不为了 2 张图调参掩盖问题。

### 实验分支：2×2 重叠切片融合（不作为默认）

`inspect_insulator_ensemble.py` 对每张图做 1 次全图 + 4 次 2×2 重叠切片推理，切片 defect 需满足「≥2 切片且平均支持置信度 ≥ 0.50」或「全图同位置已有候选」才保留，再按 IoU 0.50 合并。完整 170 张验证集（conf 0.35、overlap 0.30）结果见 `docs/cplid_ensemble_val.json`：50/50 缺陷图、0/120 正常图告警、50 个 defect 框 = 50 TP + 0 FP（相对基线 48/50、49 框 = 48 TP + 1 FP）。

**注意**：融合配置与 `overlap=0.30` 是在同一个 170 张验证集上选择的，没有独立测试集；overlap 敏感性抽查（0.20–0.40）显示 `036`、`055` 的检出会在 0 和 1 之间翻转（0.30 同时检出，0.32 只找回 055，0.20/0.25/0.35/0.40 两者都漏），说明小缺陷检出对切片几何很脆弱。因此默认批处理仍保留单次整图基线，融合只作实验分支，不能把 50/50 当作泛化结论。170 张批量墙钟 99.6 s（≈586 ms/张，包含读图、5 次 ONNX 推理、融合、标注与 JSON 写入；4 vCPU 主机 CPU，非边缘设备）。

```bash
python3 build_failure_gallery.py \
  --annotated-dir /tmp/cplid_onnx_batch/items \
  --labels-dir /path/to/cplid_yolo/labels/val \
  --out-dir demo/failure_cases
```

### 本地 HTTP 推理服务

`serve_insulator.py`（单轨）与 `serve_inspection.py`（双轨：本权重 + 轨道 A 走廊权重，共用复核台账）将同一权重封装为本地 HTTP 服务：`GET /` 上传页、`GET /health`、`POST /api/inspect`（图片二进制，返回 JSON + 标注图 Base64 + `review_id`），并提供 `POST /api/inspect_batch`（ZIP 内存解压逐张推理，上限 50 张 / 32 MB / 解压 128 MB，坏图记失败项，可选 `include_annotated=1` 返回标注图 ZIP）与单进程复核台账 `GET /api/reviews`（支持 `status`/`track`/`q`/`limit`/`offset` 筛选分页）、`POST /api/reviews/{id}/status`（`pending` / `verified` / `flagged` + 可选备注）、`GET /api/reviews/export`（字段兼容统一复核单 `review_queue`）与 `GET /api/reviews/export.csv`（按当前筛选导出 UTF-8 BOM CSV）。传 `--review-log <json>` 时每次状态变更原子写盘、重启恢复，默认仅内存。用 ONNX 权重在 4 vCPU 主机 CPU 实测：`018.jpg` 2 个 defect、`036.jpg` 0 个 defect、`0071.jpg` 0 个 defect，非图片返回 400；口径与批量入口一致。浏览器与 `curl` 实测登记 4 条、标记 1 已复核 + 1 存疑、重启后恢复并导出 `totals = items 4 / pending 2 / verified 1 / flagged 1 / with_defect 2 / critical 2 / normal 2`。ZIP 批量实测（3 张验证图 + 坏图 + 文本 + `__MACOSX`）：`totals = images 4 / processed 3 / failed 1 / with_defect 1 / critical 1 / normal 2 / annotated_files 3`，`0071/018/036` 分别登记 `svc-0001/0002/0003`，坏图 `broken.jpg` 为 `invalid_image`，文本与 `__MACOSX` 被跳过。标准库实现，无鉴权/HTTPS/限流/并发队列/多用户工单，仅本地演示；上传页还支持“导入复核 JSON”把统一复核单导出的复核状态回写台账（`POST /api/reviews/import` 或离线 `apply_review_export.py`，按 track+id 匹配、未知/非法跳过、备注保留、幂等）；接口与边界见 `docs/API_SERVICE.md`，`tests/test_service.py` 18 项、`tests/test_review_ledger.py` 10 项与 `tests/test_onnx_model.py` 4 项、`tests/test_service_bench.py` 3 项与 `tests/test_corridor_service.py` 13 项用假预测器覆盖（含台账筛选/CSV 与轨道 A ZIP 逐图 manifest），不依赖权重（项目共 100 项单测）。

## 6. 局限与下一步

- 验证集只有 170 张（50 张缺陷图），且 CPLID 缺陷含合成样本；下一步应在自采/现场巡检图上做跨域验证与人工复核。
- 6 轮 CPU 训练远未到收敛上限；GPU 上更充分训练 + 更高输入分辨率可作为消融。
- 仍不是生产系统：缺杆塔/线路台账、缺陷类型细分（自爆、破损、闪络、异物）、真实视频时序评测与多用户工单闭环（目前只有本地单进程 JSON 复核台账）。
- ONNX 模型 10.13 MB 也不入库；当前只在主机 CPU 测过延迟，下一步才是真实边缘设备（Jetson/瑞芯微等）的延迟、内存与功耗实测。
- 权重文件约 5.3 MB，不提交到 GitHub；按上面脚本可复现。完整 CPLID 数据集不重分发，仓库仅保留 5 张批量演示标注图与 3 张失败样例标注图；数据集遵循 CPLID 原仓库的学术使用约定。