# 电力线路无人机巡检 · 走廊外部隐患风险判定（MVP v0.1）

**启动日期：2026-12-23** · 状态：单图 + 批处理闭环均已跑通（真实权重推理 + 确定性风险分级 + 可选 GSD 米制换算 + 标注图 + JSON 报告 + CSV/HTML 巡检看板 + 13 项单测通过）

把已有的 YOLO11n / VisDrone 航拍目标检测能力，落到“电力线路走廊外部隐患巡检”这一应用场景：检测进入线路走廊或缓冲带的车辆、行人和非机动车，按目标类型、置信度和走廊邻近度给出 `critical / warn / info` 三级风险。

> **边界先说清楚**：本仓库**不是**电力设备本体缺陷检测成品，不检测绝缘子破损、导线断股、金具锈蚀、鸟巢等；也不把 VisDrone 交通类结果包装成电力缺陷精度。这里的“走廊”是图像内归一化多边形，风险分是像素代理分数，不是地理米制距离，也不构成生产验收结论。所有报告均标记 `human_review_required: true`。

## 它现在能做什么

- 输入一张航拍图 + 走廊多边形 JSON（归一化坐标 0–1）
- 用 YOLO11n 权重（`imgsz=960`）检测 VisDrone 10 类目标
- 按公开、确定性的规则逐目标打分并分级
- 输出带走廊叠加层和分级框的标注图，以及可审计的 JSON 报告
- **批处理**：一次加载权重处理多张巡检图（支持逐图走廊 manifest），按风险排序，输出 `batch_report.json`、`batch_summary.csv` 和本地 HTML 巡检看板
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

## 演示结果（真实运行，非手写）

样例：`demo/sample_road.jpg`（VisDrone2019-DET-val 的 1 张公开航拍图，1920×1080），走廊多边形见 `corridor.example.json`。

| 项 | 结果 |
|---|---|
| 命中事件 | 32（按演示 GSD=5 cm/px、8 m 缓冲区计算） |
| critical / warn / info | 4 / 3 / 25 |
| 最高分事件 | `car` 0.9023，位于走廊内，风险分 81.2（critical），距边界 0.0 m |
| 输出 | `demo/sample_road_annotated.jpg`、`demo/sample_road_report.json` |
| 单测 | 13/13 通过（规则 10 项 + 批处理 3 项） |

说明：32 个事件是“所有进入走廊或缓冲区且高于阈值的目标”，不代表 32 起告警事故；分值用于排序复核，不替代人工判读。GSD 与 8 m 缓冲区是演示假设值，不是相机/飞行高度实测标定。

批量演示（3 张 VisDrone 公开航拍图，逐图配置演示走廊，**不是同一真实线路**）：

| 帧 | 严重 / 关注 / 提示 | 最高分事件 |
|---|---|---|
| frame_02999 | 4 / 3 / 25 | `car` 81.2 |
| frame_03499 | 3 / 7 / 12 | `car` 77.0 |
| frame_03999 | 2 / 3 / 25 | `car` 80.1 |
| 合计（84 事件） | **9 / 13 / 62** | 3 张图均含 critical 事件 |

批处理产物见 `demo/batch/`；看板截图 `demo/batch/dashboard_screenshot.png`。排序规则：最高等级 → critical 数量 → 最高分。

![批处理巡检看板](demo/batch/dashboard_screenshot.png)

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
├── inspect_image.py              # 单图命令行入口
├── inspect_batch.py              # 批量巡检入口（权重只加载一次）
├── corridor.example.json         # 演示走廊多边形（归一化坐标）
├── demo/
│   ├── sample_road*.jpg          # VisDrone 公开样例（学术用途）
│   ├── batch_manifest.json       # 三图批处理 manifest（逐图走廊）
│   ├── sample_road_annotated.jpg # 单图演示输出
│   ├── sample_road_report.json
│   └── batch/                    # 批处理输出：items/ + CSV + JSON + HTML 看板
├── powerline_inspect/
│   ├── rules.py                  # 确定性分级规则与走廊几何判定
│   ├── inference.py              # 推理、标注与单图报告（支持复用模型）
│   └── batch.py                  # 批处理汇总、CSV 与 HTML 看板渲染
├── tests/                        # 13 项单测（规则 10 + 批处理 3，无需加载权重）
└── docs/MODEL_CARD.md            # 适用范围、指标与失败模式
```

## 从 MVP 到真实电力巡检还差什么

1. **真实数据**：电力线路走廊/杆塔通道航拍数据，重新定义缺陷或隐患类别体系并标注；VisDrone 只能做代理验证。
2. **几何标定**：已支持调用方提供 GSD 换算米制缓冲区与 `edge_distance_m`；仍需相机内外参、飞行高度/航线数据与杆塔台账，把归一化多边形换成真实地理坐标并校验 GSD 误差。
3. **小目标与切片**：沿用旧项目结论（960 优于 640，切片并非越细越好），再针对绝缘子、销钉等极小目标做切线与时序融合。
4. **告警闭环**：按杆塔/线路区段聚合多帧证据、去重、人工复核与工单状态。
5. **现场校准**：用真实告警复核数据校准类别权重和阈值，并报告漏报/误报与置信区间。

## 许可与数据归属

- 代码为本项目原创；默认未附 LICENSE，如需开源发布再由作者选定。
- 底座权重来自 Ultralytics YOLO11（AGPL-3.0）；演示数据来自 VisDrone2019-DET（学术用途），仅用于可复现实验演示。