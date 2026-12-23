# 模型卡 · 走廊外部隐患巡检（轨道 A，MVP v0.2）

> 本卡只覆盖轨道 A（VisDrone 交通目标 → 走廊外部隐患代理）。轨道 B（CPLID 绝缘子/缺陷微调）的模型卡与指标见 `docs/CPLID_FINETUNE.md`。

## 定位

在既有 YOLO11n / VisDrone 交通目标检测器之上增加一层**确定性的走廊外部隐患分级**，用于演示“检测 → 走廊几何 → 风险排序 → 人工复核”的闭环。属于可复现原型，不是电力生产系统。

## 输入 / 输出

- 输入：单张航拍 RGB 图像；归一化走廊多边形 JSON；YOLO11n 权重；可选 `gsd_cm_per_px` 与 `buffer_m`（提供后启用米制缓冲区）。
- 输出：`*_annotated.jpg`（走廊叠加 + 分级框）；`*_report.json`（模型元数据、summary、corridor 模式、逐事件 bbox/score/reason/edge_distance_m）。未提供 GSD 时 `edge_distance_m` 为 `null`，不伪造米制距离。
- 批处理：一次加载权重处理多张图，输出 `batch_report.json`、`batch_summary.csv`、`index.html` 看板；排序按最高等级 → critical 数 → 最高分。推理前做分辨率/清晰度/曝光规则检查，结果写入 `image_quality` 与看板提示，仅提示人工复核，不自动拦截。
- 事件分级：`critical` / `warn` / `info`；报告强制 `human_review_required=true`。

## 底座评测（旧 UAV 项目，VisDrone 子集）

| 指标 | v3.1 @ 960 |
|---|---|
| mAP@50 | 0.2992 |
| mAP@50-95 | 0.1703 |
| Precision | 0.4107 |
| Recall | 0.3240 |
| 验证集 | 100 张 / 6,658 框 |
| ONNX CPU 960 mean / p50 | 88.8 ms / 88.4 ms |
| ONNX CPU 640 mean / p50 | 43.8 ms / 43.7 ms |

## 适用

- 航拍图像中车辆、行人、非机动车的粗筛与风险排序演示
- 作为真实电力走廊数据到位前的端到端工程骨架
- 投递/作品集中的可运行案例与评测题底稿

## 不适用 / 失败模式

- **不检测电力设备缺陷**：无绝缘子、导线、金具、鸟巢等类别，相关结论一律不能由本模型给出。
- **地理距离默认不可用**：未提供 GSD 时，走廊缓冲区按图像宽度比例计算；提供 GSD 后是按调用方输入换算的近似米制距离，仍缺少相机内外参与现场标定验证，不能当测绘结果。
- **小目标弱**：VisDrone 子集上 bicycle mAP50 0.027、pedestrian 0.156；远距小目标易漏检。
- **时序仅逻辑演示**：单图/批处理之外提供 `inspect_sequence.py`，用 IoU/中心距贪心关联相邻帧同类事件；演示序列由单图平移裁剪构造，不是真实视频评估，也不做生产级跟踪、工单闭环。
- **域偏移**：VisDrone 为城市/道路航拍，与电力线路走廊背景、俯拍角度、光照差异大；不能直接声称现场可用。
- **权重阈值未校准**：类别权重和 70/40 阈值是工程初始值，未用事故或现场复核数据拟合。

## 可复现性

- 单测：`python3 -m unittest discover -s tests -v`（100 项，不依赖权重；覆盖归一化/米制缓冲、阈值、HTML 转义、两条线的批处理汇总、CPLID 切分、多帧时序、统一复核单、图像质量前置检查、切片融合逻辑、本地 HTTP 服务、ZIP 批量检测、复核台账筛选/分页/CSV 导出、轨道 A 走廊 HTTP 服务与逐图 manifest、服务基准辅助函数、走廊评估纯函数与鲁棒性扰动/汇总纯函数）。
- 复核闭环：统一复核单导出 `review_state_*.json` 可通过本地服务上传页“导入复核 JSON”（`POST /api/reviews/import`）或离线 `apply_review_export.py` 回写服务台账；只更新已存在的 `track+id` 条目，未知/非法跳过，状态/备注未变时幂等，浏览器导出缺省 `note` 时保留服务端原备注。实测 3 条台账导入 2 条匹配 + 1 条未知，备注保留；仍无鉴权/多用户/审计日志，不是工单系统。
- 轨道 B 鲁棒性（实验评估）：CPLID val 170 张、9 种合成退化、固定 ONNX 640 / conf 0.35：clean 基线 48/50 缺陷图、0/120 正常图误报、49 框 = 48 TP + 1 FP + 2 FN（F1 0.970）；最差召回 σ=2 模糊 46/50（0.920），最差框 F1 JPEG Q30 0.951（48 TP + 3 FP + 2 FN）；9 条件正常图均 0 误报。仅是同批验证图上的合成退化敏感度，不是现场泛化或鲁棒性训练。详见 `docs/cplid_robustness.json`、`evaluate_insulator_robustness.py` 与在线报告 `/powerline/robustness/`。
- 轨道 A 评估（防泄漏）：完整 VisDrone val 548 张按旧训练/旧验证文件名拆为 `train_seen` 300 / `legacy_val` 100 / `clean_holdout` 148；主口径 clean_holdout PT mAP50 0.2682 / mAP50-95 0.1552，合成走廊代理事件 P/R/F1 0.613/0.426/0.503；ONNX 0.2726 / 0.1585、0.609/0.431/0.505。全量 548 张 PT mAP50 0.3026 含 300 张训练重叠，只作泄漏对照；合成走廊与 160 px 缓冲区覆盖每张图中央带，图像级 148/148 不具区分度。详见 `docs/corridor_val_eval.json`、`evaluate_corridor.py` 与在线报告 `/powerline/eval/`。
- 本地 HTTP 服务：`serve_inspection.py` 加载双轨权重，其中轨道 A 提供 `GET /corridor` 上传页、`POST /api/corridor/inspect`（JSON + Base64，支持归一化代理与 GSD 米制缓冲）与 `POST /api/corridor/inspect_batch`（ZIP 批量，查询参数作默认值；ZIP 根目录 `corridor_manifest.json` 可按文件名逐图覆盖多边形/GSD/buffer/conf，兼容离线 manifest 的 items 格式），与轨道 B 共享复核台账（支持状态/轨道/关键词筛选分页与 JSON/CSV 导出）；`sample_road.jpg` 实测 32 事件（4/3/25）与 `demo/sample_road_report.json` 一致，三张样例 ZIP 共享多边形批量为 85 事件（10/10/65）、坏图记失败项；把 `demo/batch_manifest.json` 作为 `corridor_manifest.json` 放进 ZIP 后逐图批量 84 事件（9/13/62），与离线批量事件数/分级/多边形逐项一致；GSD/缓冲区仍为调用方假设值，不是现场标定。`benchmark_service.py` 在 4 vCPU 主机 CPU 上实测双轨服务 1/2/4 并发（每档 8 个请求、0 错误）：并发提高只带来有限吞吐上升与明显排队延迟，详见 `docs/service_bench.json`，不是边缘设备数据。
- 演示：见 README “快速开始”；本仓库报告在 `demo/sample_road_report.json`。
- 底座指标来源：旧项目 `uav2/v31_metrics.json` 与 `uav2/onnx_latency_v31.json`（同一验证集、同口径评测）。
## 可选 ONNX 推理路径（轨道 A）

- `load_model("*.onnx")` 走 `powerline_inspect/onnx_model.py`（ONNX Runtime，不依赖 PyTorch/Ultralytics 做轨道 A 推理）；`serve_inspection.py --corridor-weights .../uav_y11n_960_v31.onnx` 可启动统一服务。
- 与 PyTorch 权重在 3 张 VisDrone 演示图上对照（conf=0.25、iou=0.7、同类 IoU≥0.5，`docs/corridor_onnx_verify.json`）：检测框 106 vs 110、匹配 94（平均 IoU 0.94）、PyTorch 独有 12 / ONNX 独有 16；走廊事件 84 vs 88；端到端推理中位延迟 PyTorch 95.0 ms vs ONNX 133.8 ms（15 样本、主机 CPU）。
- 结论：ONNX 在本机没有更快，且与 PyTorch 存在少量框/置信度差异，不是数值等价；只作为可选的无 PyTorch 部署路径，不宣称精度提升或加速。
