# 轨道 B · CPLID 绝缘子 / 缺陷检测微调记录

**状态：已在真实公开电力数据集上完成 YOLO11n 微调与评测**（2026-12-23，4 vCPU CPU，6 轮）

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

### 运行点评测（conf=0.25，IoU=0.5，验证集 50 张缺陷图）

| 指标 | 数值 |
|---|---|
| 缺陷图级召回（50 张中检出） | 48 / 50 = **0.96** |
| defect 框召回 | 48 / 50 = **0.96** |
| defect 框精确率 | 48 / 50 = **0.96** |

注意：该运行点只在验证集的缺陷图上统计；不能外推到未见的线路、相机、光照或真实自然缺陷。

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
  --out-dir <OUT_DIR> --imgsz 640 --conf 0.25
```

## 6. 局限与下一步

- 验证集只有 170 张（50 张缺陷图），且 CPLID 缺陷含合成样本；下一步应在自采/现场巡检图上做跨域验证与人工复核。
- 6 轮 CPU 训练远未到收敛上限；GPU 上更充分训练 + 更高输入分辨率可作为消融。
- 仍不是生产系统：缺杆塔/线路台账、缺陷类型细分（自爆、破损、闪络、异物）、时序去重与工单闭环。
- 权重文件约 5.3 MB，不提交到 GitHub；按上面脚本可复现。数据集遵循 CPLID 原仓库的学术使用约定，本仓库不重分发 CPLID 图像。