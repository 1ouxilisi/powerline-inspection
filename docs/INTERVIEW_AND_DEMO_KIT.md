# 电力巡检项目 · 面试与演示讲解包

**用途**：平台投递、远程面试、客户沟通时，用 30 秒到 2 分钟讲清楚 `powerline-inspection`；所有数字都能在仓库或在线复核单里点开核对。

- 在线复核看板：<https://1ouxilisi.github.io/powerline/>
- 轨道 A 走廊代理评估（548 张泄漏审计）：<https://1ouxilisi.github.io/powerline/eval/>
- 仓库：<https://github.com/1ouxilisi/powerline-inspection>
- 一页纸 PDF：`docs/powerline-inspection-one-pager.pdf`

---

## 1. 30 秒版本（电话/初次沟通）

> 我做了一个电力线路无人机巡检原型，分成两条独立的线：轨道 A 用公开 VisDrone 航拍检测器做“线路走廊外部隐患”代理，检测进入走廊的车辆、行人和非机动车，按类别权重 × 置信度 × 邻近度给出三级风险；轨道 B 在公开 CPLID 绝缘子数据集上微调 YOLO11n，直接检测绝缘子串和缺陷候选，验证集 mAP50 0.961，按推荐运行点 50 张缺陷图能检出 48 张。两条线指标不混用，批处理结果汇总成在线复核单，可以在浏览器里标记已复核/存疑并导出 JSON。代码、测试和局限说明都在仓库里。

English (optional):
> I built a UAV power-line inspection prototype with two deliberately separate tracks: a corridor-hazard proxy on VisDrone (ranking vehicles, pedestrians and bicycles near a normalized corridor polygon), and an insulator-defect detector fine-tuned on the public CPLID dataset (mAP50 0.961; 48/50 defect images detected at the selected operating point). The two tracks never share metrics, and their batch outputs are merged into a live review queue with browser-local review status and JSON export.

---

## 2. 2 分钟演示路径（边点边讲）

1. **打开在线复核单**：先指顶部四张卡——3 张走廊图、5 张绝缘子图、6 条 P1 复核项、人工复核“必需”。说明“这不是生产验收，两个演示批次来自不同公开数据集，不是同一次巡检”。
2. **点轨道 A 看板**：轨道 A 卡片还有“多帧时序看板”入口（3 帧 / 145 事件 → 60 条 track）；3 张图合计 84 个事件（严重 9 / 关注 13 / 提示 62），最高分 `car 81.2`；说明走廊是归一化多边形，GSD=5 cm/px、8 m 是演示假设，未提供 GSD 时距离输出 null。
3. **点轨道 B 看板**：5 张验证图演示（3 张缺陷候选、2 张正常），最高 defect 置信度 0.88；再翻到 README 的完整 170 张核对：48/50 缺陷图、120 正常图 0 误报，49 个 defect 框 = 48 TP + 1 FP（`018` 图多出 1 个框）。
3b. **打开评估页**：从复核单页头点“走廊验证集评估（548 张 · 泄漏审计）”。先指 4 张卡：548 张全量、300 张旧训练重叠、100 张旧验证、148 张干净留出；强调旧训练 300 张其实来自完整 val 548 张，所以全量 mAP50 0.3026 不能当泛化。主口径只看 148 张 clean_holdout：PT mAP50 0.2682 / mAP50-95 0.1552、事件 F1 0.503；ONNX 0.2726 / 0.1585、0.505，差距很小但不等价；合成走廊覆盖每张图中央带，图像级 148/148 不具区分度，`bicycle` AP50 仅 0.033。
3c. **点评估页底部“轨道 B 绝缘子鲁棒性测试”**：展示 9 种合成退化 × 170 张的结果——clean 48/50 缺陷图、0/120 正常图误报、框 F1 0.970；最差召回 σ=2 模糊 46/50（漏检 022/036/174/211），最差框 F1 JPEG Q30 0.951（48 TP + 3 FP + 2 FN）；9 个条件正常图都 0 误报。主动说明：这是同一批验证图的合成退化，不是现场雨雾/跨相机，也不是鲁棒性训练；压暗/轻模糊召回反而略高是因为只有 50 张缺陷图，不能据此说“鲁棒性达标”。
3d. **演示复核 JSON 回写服务台账（可选）**：打开本地服务上传页（`http://127.0.0.1:8000/`），点“导入复核 JSON”选择统一复核单导出的 `review_state_*.json`，页面显示“导入完成：匹配 2 条（变更 2，未知 1，无效 0）”并刷新台账；说明只更新已存在的 `track+id` 条目、未知/非法只计数跳过、导出不含备注时保留原备注、重复导入 `changed=0`；离线可用 `apply_review_export.py` 合并服务导出 JSON。边界：仍无鉴权/多用户/审计日志，不是工单系统。
4. **回到复核单**：把一条改成“已复核”，右上角进度变成 `已复核 1 / 6`；切“已复核”筛选，再点“轨道 A / 轨道 B”组合筛选（进度旁会显示“显示 X / 6”）；点“导出复核 JSON”。说明筛选只影响显示、导出仍含全部 6 条，状态只存当前浏览器 `localStorage`，不写回服务器。可再点“示例服务台账”下载本地服务导出的 JSON，再点“导入服务台账 JSON”选择它：队列追加 5 条真实服务条目（3 走廊 + 2 绝缘子，含 2 已复核 / 1 存疑 / 2 待复核，备注可见），状态显示 `已复核 2 / 11 · 存疑 1`；重复导入会提示跳过 5 条；导入条目只在浏览器内展示与标记，不上传服务器、不写回服务台账。
5. **收尾**：打开 `docs/powerline-inspection-one-pager.pdf` 或 README，指出 100 项单测、图像质量前置提示、运行点扫描和限制说明，强调“指标不离开数据边界”。

---

## 3. 高频追问与答法

**问：为什么用车辆/行人检测做电力巡检？这不是交通检测吗？**
> 对，轨道 A 明确只是“线路走廊外部隐患”的代理任务，不检测电力设备本体缺陷，也不拿 VisDrone 精度冒充电力缺陷精度。真正接近电力设备本体缺陷的是轨道 B：CPLID 上的 `insulator` 与 `defect` 两类检测。分两条线正是为了避免把代理任务包装成电力缺陷能力。

**问：为什么最终选 `conf=0.35`？**
> 同权重扫描 640/960 与 0.10–0.50 后，640/0.35 在 50 张缺陷图上保持 48 张召回，全验证集只有 1 个额外 defect 框；0.25 会增加到 2 个，0.50 会少检出 1 张（47/50）。如果客户更在意零额外框，可切 0.50，代价是漏 1 张。原始扫描在 `docs/cplid_sweep.json`。

**问：mAP50 0.961 是不是太高，能直接上现场吗？**
> 不能直接上现场。CPLID 验证集只有 170 张（50 张缺陷图），且缺陷图像部分为合成/扩增；训练只有 4 vCPU 6 轮。这个数字说明在公开数据同分布划分上链路可复现，不代表跨线路、跨相机、跨光照的现场泛化。下一步需要现场复核集和 GSD/相机标定。

**问：GSD 米制距离怎么算，为什么未提供时输出 null？**
> 提供 `gsd_cm_per_px` 时，缓冲区像素 = `buffer_m × 100 / gsd_cm_per_px`；目标在走廊外时，用边界距离减去半个短边再换算 `edge_distance_m`。没有 GSD 时只用图像宽度比例的归一化代理，`edge_distance_m` 输出 `null`，不伪造米制距离。

**问：VisDrone 全量 548 张 mAP50 0.30 能直接写进简历吗？**
> 不能这样写。我们发现旧训练用的 300 张其实来自完整 VisDrone val 548 张，旧验证 100 张也来自其中，直接报全量 0.3026 是把训练图算进了验证。按文件名拆开后，真正既没训练也没用于旧验证的 clean_holdout 只有 148 张：PT mAP50 0.2682 / mAP50-95 0.1552，合成走廊代理事件 P/R/F1 0.613/0.426/0.503；ONNX 0.2726 / 0.1585、0.609/0.431/0.505。而且这是固定合成走廊 + GSD 5.0/buffer 8.0 m 假设下的代理评估，不是现场指标，我在报告首页和简历口径都只写 148 张留出值并注明代理。

**问：绝缘子的鲁棒性怎么测的？**
> 在同一批 CPLID 170 张图上做了 9 种确定性合成退化（亮度、对比度、σ=1/2 模糊、JPEG Q30、0.5× 降采样、σ=12 噪声），固定 ONNX 640 / conf 0.35。最差召回是 σ=2 模糊 46/50，最差框 F1 是 JPEG Q30 0.951（3 FP），所有条件正常图 0 误报。但这只是合成退化敏感度，样本只有 50 张缺陷图，不是现场跨域测试，也没有做扰动训练，所以我不拿它当“鲁棒性达标”或生产验收。

**问：一个 ZIP 里每张图的走廊多边形不同怎么办？**
> `POST /api/corridor/inspect_batch` 支持 ZIP 根目录放一个 `corridor_manifest.json`，格式兼容离线 `inspect_batch.py` 的 `items`（`image` + `corridor` + 可选 GSD/buffer/conf），也支持 `defaults + images` 写法；优先级是单图配置 > manifest defaults > 查询参数 > 服务默认值。实测把 `demo/batch_manifest.json` 改名成 `corridor_manifest.json` 与三张样例图打包，不传查询参数上传：匹配 3/3，84 事件（9/13/62），逐图 32/22/30，与离线批量报告逐项一致；而共享多边形批量下中间那张是 23 事件。未知图片名忽略并计数，单图配置非法只记该图失败，manifest 结构错误返回 400 `invalid_manifest`、超过 64 KB 返回 413 `manifest_too_large`。

**问：台账条目多了怎么查和导出？**
> `GET /api/reviews` 支持 `status` / `track` / `q` / `limit` / `offset`，响应保留全局 `totals` 并返回 `selection.matched/returned`；`GET /api/reviews/export.csv` 按相同筛选导出带 UTF-8 BOM 的 CSV，并对前导 `= + - @` 做公式注入转义。上传页直接有状态/轨道/关键词筛选栏和“导出筛选 CSV”按钮。实测示例 5 条台账筛 `track=corridor&q=目标` 匹配 3 条；筛 `track=corridor&status=flagged` 的 CSV 只有 `svc-0002` 一行。**边界**：线性扫描最多 100 条本地内存台账，不是数据库查询、全文检索或审计导出。

**问：浏览器复核后的状态怎么回到服务台账？**
> 统一复核单点“导出复核 JSON”得到 `review_state_*.json`，在本地服务上传页点“导入复核 JSON”即调用 `POST /api/reviews/import` 回写（或离线用 `apply_review_export.py` 合并服务导出 JSON）。只更新已存在的 `track+id` 条目，未知/非法条目只计数跳过；导出默认没有备注字段，所以服务端原备注会保留，只有显式传 `note` 才覆盖；状态/备注未变化时幂等 `changed=0`。实测 3 条台账匹配 2 条、备注保留。仍是无鉴权的本地演示，不是工单系统。

**问：浏览器复核后的状态怎么回到服务台账？**
> 统一复核单点“导出复核 JSON”得到 `review_state_*.json`，在本地服务上传页点“导入复核 JSON”即调用 `POST /api/reviews/import` 回写（或离线用 `apply_review_export.py` 合并服务导出 JSON）。只更新已存在的 `track+id` 条目，未知/非法条目只计数跳过；导出默认没有备注字段，所以服务端原备注会保留，只有显式传 `note` 才覆盖；状态/备注未变化时幂等 `changed=0`。实测 3 条台账匹配 2 条、备注保留。仍是无鉴权的本地演示，不是工单系统。

**问：统一复核单把两条轨道混在一起排序，分数能直接比吗？**
> 不能。队列只是按两条轨道各自的 0–100 输出做展示排序，方便演示统一入口；页面脚注和 README 都明确写了，两条轨道模型与数据集不同，分值不代表可比的现场风险。实际落地应该按轨道分别设阈值和 SLA。

**问：有时序/多帧处理吗？**
> 有 `inspect_sequence.py`：把相邻帧同类事件按 IoU 与中心距贪心关联成 track，输出时间线看板；演示用同一张公开样例图平移裁剪成 3 帧，逐帧 145 个事件合并为 60 条 track（47 条跨帧持续）。这只验证关联与去重逻辑，不是真实飞行视频跟踪精度。

**问：这个项目里哪部分最能代表工程能力？**
> 不是单个模型分数，而是完整闭环：数据切分与可复现训练 → 运行点扫描 → 单图/批处理 → 统一复核队列 → 浏览器本地复核状态与 JSON 导出（可导入服务台账 `service_review_ledger` JSON，按 `track:id` 去重并保留原备注，不上传） → 本地 HTTP 服务（单轨绝缘子上传页 + ZIP 批量；双轨入口另含轨道 A 走廊页面/接口；共享单进程复核台账，支持 JSON 落盘与导出）→ 100 项无权重单测和文档限制说明。每个数字都有脚本或 JSON 出处。

**问：有失败样例吗？漏检和误报在哪？**
> 有，在在线复核单右上角“已知失败样例（2 漏检 + 1 多框）”。完整 170 张验证集里漏检 `036`、`055`（真值有 1 个 defect，模型 0 个），`018` 真值 1 个框但模型出了 2 个候选（0.86 critical + 0.39 warn，记 1 个 FP）；页面叠了青色 GT 框。我们没为了这 2 张漏检去调默认阈值掩盖问题。后续确实做了 2×2 重叠切片融合实验：同一 170 张验证集、overlap=0.30 时做到 50/50、0 FP，但 overlap 扫 0.20–0.40 时 `036`/`055` 的检出会在 0 和 1 之间翻转，说明小缺陷检出对切片几何很脆弱；又因为配置是在同一验证集上选的、没有独立测试集，所以融合只作为实验分支，不替换默认基线和失败样例页，详见 `docs/cplid_ensemble_val.json`。

**问：切片融合为什么没有直接替换基线？**
> 因为证据还不够硬。2×2 融合在同一 170 张验证集、overlap=0.30 时是 50/50、0 FP，但 `036`、`055` 只在特定切片几何下被检出（overlap 0.32 只找回 055，0.20/0.25/0.35/0.40 两个都漏），而且没有独立测试集；这更像“验证集上选出来的脆弱收益”，不适合包装成稳定提升。保留实验 CLI 和完整敏感性 JSON，比直接换默认入口更诚实、也更能说明评测能力。

**问：除了脚本和看板，有没有做成可调用的应用服务？**
> 有本地 HTTP 服务 `serve_insulator.py`：`GET /` 是上传页，`POST /api/inspect` 接收图片二进制返回缺陷候选、质量状态、标注图 Base64、`review_id` 与 `human_review_required`，`GET /health` 探活；`POST /api/inspect_batch` 接收 ZIP，在内存中按扩展名筛图逐张推理（上限 50 张 / ZIP 32 MB / 解压 128 MB，坏图记失败项不中断整批，可选 `include_annotated=1` 返回标注图 ZIP），实测 3 张验证图 + 1 张坏图 + 文本 + `__MACOSX`：`images 4 / processed 3 / failed 1 / with_defect 1 / critical 1 / normal 2`，坏图 `invalid_image`，文本与 `__MACOSX` 被跳过，成功项自动登记台账。下方是服务端复核台账：`GET /api/reviews` 列表（支持 `status`/`track`/`q`/`limit`/`offset` 筛选分页）、`POST /api/reviews/{id}/status` 标记待复核/已复核/存疑并写备注、`GET /api/reviews/export` 导出与统一复核单字段兼容的 JSON、`GET /api/reviews/export.csv` 按筛选导出 CSV；传 `--review-log` 时原子写 JSON 文件、重启恢复，默认只存内存。标准库 `ThreadingHTTPServer`，不引入 Web 框架；本地 ONNX 实测单图 `018` 返回 2 个 defect、`036` 0 个、正常图 `0071` 0 个，与批量口径一致；台账登记 4 条后经 `curl` 与浏览器标记 1 已复核 + 1 存疑，重启恢复并导出 `totals = 4 / pending 2 / verified 1 / flagged 1`。另有双轨统一入口 `serve_inspection.py`：同时加载轨道 B ONNX 与轨道 A `uav_y11n_960_v31_best.pt`，新增 `GET /corridor` 页面、`POST /api/corridor/inspect`（JSON：`image_b64` + `corridor_polygon`，可选 `gsd_cm_per_px` / `buffer_m` / `buffer_ratio` / `conf` / `name`）与 `POST /api/corridor/inspect_batch`（原始 ZIP + 查询参数，所有帧共用同一多边形，坏图记失败项，可返回标注图 ZIP），与绝缘子共用同一复核台账；三张样例 ZIP 批量实测 `images 4 / processed 3 / failed 1 / events 85（10/10/65）/ annotated_files 3`；`sample_road.jpg` + 默认多边形 + GSD 5.0/buffer_m 8.0 实测 32 事件（4 critical / 3 warn / 25 info）、`car 81.2`，与既有单图报告一致；去掉 GSD 的归一化代理模式为 34 事件（4/5/25）、`edge_distance_m=null`，差异只是缓冲区几何不同；共享台账实测 2 条走廊 + 1 条绝缘子，导出 `source.tracks` 同时列出两条权重。另用 `benchmark_service.py` 在 4 vCPU 主机 CPU 上实测（客户端与服务同机、单图、每档 8 个请求、全部 0 错误）：并发 1→2→4 时走廊单图 p50 201.8→302.7→454.5 ms、rps 4.63→6.36→7.54，绝缘子单图 p50 80.0→131.2→215.1 ms、rps 10.90→12.95→13.57——服务端用锁串行调用预测器，HTTP/编解码在锁外，所以并发只小幅提升吞吐、主要增加排队；样本小、两次运行有波动，只作量级参考，不是 SLA 或边缘设备数据。它只用于本地演示和接口验证，没做鉴权、HTTPS、并发队列、多用户隔离或正式工单，ZIP 也是内存同步批处理而非流式/分布式，不能说是生产服务。GSD/缓冲区仍是调用方假设值，不是现场标定。轨道 A 也支持可选 ONNX 路径（`load_model` 自动识别 `.onnx`）：3 张演示图上与 PyTorch 对照为 106 vs 110 个框、同类 IoU≥0.5 匹配 94、走廊事件 84 vs 88，端到端推理中位 95.0 ms vs 133.8 ms（15 样本、主机 CPU）——本机 ONNX 没有更快且不是数值等价，只作为无 PyTorch 依赖的部署选项。测试用假预测器覆盖单图服务 + HTTP 18 项、批量检测 5 项、复核台账 10 项、轨道 A 服务 13 项（含 ZIP 逐图 manifest）、服务基准 3 项、ONNX 辅助 4 项，不依赖权重。

**问：推理延迟怎么样，能上边缘设备吗？**
> 轨道 B 已导出静态 640 ONNX（10.13 MB），在 4 vCPU 主机上用 onnxruntime 测 batch=1 单张：4 线程均值 59.5 ms（P95 64.7 ms），1 线程 80.8 ms。导出后在同一 170 张验证集上复核：mAP50 0.9616、mAP50-95 0.7061，与 PyTorch 的 0.9610 / 0.7088 基本一致，defect mAP50 0.9791，说明转换没有破坏精度。并且直接用 ONNX 权重在完整 170 张验证集上按 conf=0.35 批量巡检，缺陷结果与 PyTorch 完全一致：48/50 缺陷图、120 正常图 0 误报、49 个 defect 框（48 TP + 1 FP，018 多 1 框）。但这只是主机 CPU 延迟，不是 Jetson/瑞芯微实测，也没算图像解码、存储和告警上报，不能直接说已上边缘设备。

**问：你下一步会补什么？**
> 优先级：1）真实线路/杆塔与 GSD 标定；2）现场缺陷小样本复核集，做跨域评测；3）多用户鉴权、数据库与正式工单流转（已有本地单进程 JSON 复核台账）；4）真实边缘设备（Jetson/瑞芯微）的延迟、内存与功耗实测。不会先堆更多模型，先把现场数据和验收口径补上。

---

## 4. 可直接复用的短文案

**中文私信/邮件一句版**
> 你好，我做了一个电力巡检视觉原型：两条独立轨道（走廊外部隐患代理 + CPLID 绝缘子缺陷微调），带批处理看板、统一复核单（可导入本地服务台账导出）、在线可点击复核和 100 项测试。方便的话可以看这个在线复核页：https://1ouxilisi.github.io/powerline/ ，一页纸和代码都在里面。

**English one-liner**
> I built a two-track UAV power-line inspection prototype — a VisDrone corridor-hazard proxy and a CPLID insulator-defect YOLO11n fine-tune — with batch dashboards, a live review queue and 82 unit tests: https://1ouxilisi.github.io/powerline/

---

## 5. 不要说的话（边界）

- 不说“检测到电力设备缺陷精度 96.1%”而不提 CPLID 验证集规模与合成缺陷。
- 不说轨道 A 能检测绝缘子、导线、鸟巢或断股。
- 不说米制距离已经过现场标定。
- 不说浏览器本地复核状态写回了服务器，也不说本地单进程 JSON 台账等于生产工单系统。
- 不把“统一复核单”的跨轨排序解释为统一风险等级。
- 不说“已经部署到边缘设备/ Jetson”或把主机 CPU 59.5 ms 说成边缘端延迟。
