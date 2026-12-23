# 本地 HTTP 推理服务（绝缘子缺陷 + 走廊外部隐患）

> 定位：把轨道 B（CPLID 绝缘子缺陷）与轨道 A（VisDrone 走廊外部隐患代理）的权重包成本地可调用的 HTTP 服务、上传页与共享单进程复核台账，用于远程调试、演示和“模型 → 应用 → 复核记录 → 导出”接口验证。**不是生产服务**：无鉴权、无 HTTPS、无任务队列、非多用户工单系统，所有结果仍要求人工复核。

## 启动

```bash
python3 serve_insulator.py \
  --weights /path/to/cplid_y11n_640.onnx \
  --host 127.0.0.1 --port 8000 \
  --imgsz 640 --conf 0.35 --critical-conf 0.50 \
  --review-log /tmp/powerline_review_ledger.json \
  --max-review-items 100
```

启动时加载一次权重并做一次 640×640 预热；本地 ONNX 首次加载 + 预热约 7–8 秒（含 ONNX Runtime 初始化，4 vCPU 主机 CPU），之后复用同一模型实例。服务仅用 Python 标准库 `http.server.ThreadingHTTPServer`，不引入 Web 框架；推理调用在进程内用锁串行化。

`--review-log` 可选：传入 JSON 文件路径时每次登记/更新复核状态都会原子写盘（临时文件 + `os.replace`），重启后自动恢复；不传则仅保存在进程内存，重启清空。`--max-review-items` 默认 100，超出后丢弃最旧条目。

浏览器打开 `http://127.0.0.1:8000/` 即为上传页：选图 → 设 `conf` → 点击“开始检测” → 显示模型标注图、缺陷/绝缘子计数、质量状态与 JSON 摘要；下方还有“批量检测（ZIP）”面板（一次上传压缩包，逐张推理并登记台账）与服务端复核台账（可修改待复核 / 已复核 / 存疑状态、填写可选备注 ≤200 字符，支持状态/轨道/关键词筛选、分页与 JSON/CSV 导出）。页面无外链资源。

![本地上传页截图](service_screenshot.png)

带服务端复核台账的页面（上传 `018.jpg` 后，台账含 4 条记录：1 条已复核、1 条存疑、2 条待复核）：

![上传页与复核台账截图](service_review_screenshot.png)

批量检测 ZIP 面板实测（ZIP 内 3 张有效图 + 1 张坏图 + 1 个文本文件 + 1 个 `__MACOSX` 条目：文本与 `__MACOSX` 被跳过，坏图记为失败项，其余 3 张登记台账）：

![上传页 ZIP 批量面板截图](service_batch_screenshot.png)

## 双轨统一入口（`serve_inspection.py`）

`serve_inspection.py` 同时加载两条轨道权重，共用一个复核台账与台账文件：绝缘子接口/上传页与上面一致（`/`、`/api/inspect`、`/api/inspect_batch`），新增轨道 A 页面 `GET /corridor` 与 `POST /api/corridor/inspect`；`GET /api/reviews`、`POST /api/reviews/{id}/status`、`GET /api/reviews/export`、`GET /api/reviews/export.csv` 覆盖两条轨道（条目 `track` 为 `corridor` 或 `insulator`）。

```bash
python3 serve_inspection.py \
  --insulator-weights /path/to/cplid_y11n_640.onnx \
  --corridor-weights /path/to/uav_y11n_960_v31_best.pt \
  --host 127.0.0.1 --port 8000 \
  --review-log /tmp/powerline_review_ledger.json
```

轨道 A 接口为 JSON + Base64（走廊多边形放在请求体里，避免查询串过长）：

```bash
curl -s -X POST -H 'Content-Type: application/json' \
  -d '{"image_b64":"<base64 JPEG/PNG>","corridor_polygon":[[0.37,0.0],[0.54,0.0],[0.61,0.55],[0.58,1.0],[0.27,1.0],[0.42,0.55]],"gsd_cm_per_px":5.0,"buffer_m":8.0,"conf":0.25,"name":"sample_road.jpg"}' \
  http://127.0.0.1:8000/api/corridor/inspect | python3 -m json.tool | head -40
```

轨道 A `POST /api/corridor/inspect` 请求体字段：

- `image_b64`（必填）：图片 Base64，可带 `data:image/...;base64,` 前缀；解码后上限 8 MB
- `corridor_polygon`（必填）：3–64 个归一化 `[x, y]` 点，坐标须在 `0..1`
- `gsd_cm_per_px`（可选，>0）：提供时按 `buffer_m` 走米制缓冲模式（`corridor.mode = "metric_gsd"`）；不提供时按 `buffer_ratio` 走归一化代理模式（`normalized_proxy`，`edge_distance_m = null`）
- `buffer_m`（可选，默认 10.0，>0）、`buffer_ratio`（可选，默认 0.12，>0）、`conf`（可选，默认 0.25，`(0,1]`）、`name`（可选，展示文件名）
- 请求体上限 12 MB；`Content-Type` 必须为 `application/json`
- 返回：`track: "corridor"`、`review_id`、`model`、`image_size`、`image_name`、`corridor`（`polygon_norm`、`mode`、`buffer_ratio`、`buffer_m`、`gsd_cm_per_px`、`buffer_px`）、`operating_point`、`image_quality`、`summary`（`total`、`counts`、`max_level`、`top_events`）、`events`（含 `class_name`、`confidence`、`bbox_px`、`inside_corridor`、`edge_distance_m`、`risk_score`、`level`、`reason`）、`annotated_image_b64`、`human_review_required: true`、`scope_note`

台账中的轨道 A 条目字段：`track="corridor"`、`id`/`review_id`、`image`、`level`（`critical`/`warn`/`info`/`none`）、`issue`、`score`（最高风险分，无事件为 0）、`metric_label="风险分"`、`detail`（`目标 N · 严重 a · 关注 b · 提示 c`）、`event_count`、`critical_count`、`warn_count`、`info_count`、`max_level`、`max_risk_score`、`image_quality`、`operating_point`、`weights`、`review_status`、`review_note` 等；导出 `source.tracks` 同时列出两条轨道权重，`totals` 增加 `corridor_items`、`insulator_items`、`corridor_with_target`（`with_defect`/`normal` 仍只统计绝缘子条目，`critical` 统计两条轨道中含严重项的条目）。

轨道 A 权重 `--corridor-weights` 既可以是 `.pt`（Ultralytics），也可以是静态 `.onnx`（由 `load_model` 自动识别，走轻量 ONNX Runtime 封装 `powerline_inspect/onnx_model.py`，不依赖 PyTorch/Ultralytics 做轨道 A 推理；ONNX 输入尺寸须与 `--corridor-imgsz` 一致，默认 960）。ONNX 只是可选的部署路径，不与 PyTorch 等价：`verify_corridor_onnx.py` 在 3 张 VisDrone 演示图上对照（conf=0.25、iou=0.7、同类 IoU≥0.5 贪心匹配，`docs/corridor_onnx_verify.json`）——检测框 PyTorch 106 个 / ONNX 110 个，匹配 94 个（匹配平均 IoU 0.94），PyTorch 独有 12 个、ONNX 独有 16 个，最大置信度差 0.2183；走廊规则事件 84 vs 88（逐图 32→34、22→24、30→30）。端到端模型调用（含前/后处理、不含 HTTP/编码，主机 CPU 同进程交替、每图 5 次共 15 样本）中位延迟 PyTorch 95.0 ms（60.2–158.9）vs ONNX 133.8 ms（105.4–361.4）——本机上 ONNX 没有更快。用轨道 A ONNX 权重启动统一服务实测：`sample_road.jpg` 单图 34 事件（4 critical / 5 warn / 25 info），三张样例 ZIP 批量（默认多边形、GSD 5.0 / buffer 8.0）92 事件（10/14/68）、3 张标注图，而 PyTorch 权重下分别为 32 事件（4/3/25）与 85 事件（10/10/65）。这些差异只说明导出后少量边界框/置信度变化，不构成精度提升或等价声明。

轨道 A 页面实测截图（`sample_road.jpg`，默认走廊多边形，GSD=5.0、buffer_m=8.0；页面无外链资源）：

![轨道 A 走廊外部隐患上传页截图](service_corridor_screenshot.png)

双轨实测（4 vCPU 主机 CPU，权重 `cplid_y11n_640.onnx` + `uav_y11n_960_v31_best.pt`；启动预热分别约 8.5 s / 0.5 s）：

- `sample_road.jpg` + 默认多边形 + GSD=5.0 / buffer_m=8.0：`summary.total=32`、`counts={critical:4, warn:3, info:25}`、`max_level=critical`、`buffer_px=160.0`、`mode=metric_gsd`，最高事件 `car 0.9023 / score 81.2 / critical / edge_distance_m 0.0`；与既有 `demo/sample_road_report.json` 的 32 事件（4/3/25）一致。
- 同一张图去掉 GSD 与 buffer_m（归一化代理模式）：34 事件（4 critical / 5 warn / 25 info），`edge_distance_m` 为 `null`，`mode=normalized_proxy`——差异来自缓冲区几何不同，不是精度提升。
- 共享台账实测：连续登记 2 条走廊（GSD 与归一化各 1 条）+ 1 条绝缘子 `018.jpg`（2 defect / critical），`totals = items 3 / pending 2 / verified 1 / flagged 0 / corridor_items 2 / insulator_items 1 / with_defect 1 / normal 0 / corridor_with_target 2 / critical 3`；把 `svc-0001` 标为 `verified` 并写备注后导出，`source.tracks = {"insulator": "cplid_y11n_640.onnx", "corridor": "uav_y11n_960_v31_best.pt"}`，`review_queue` 同时含 `corridor` 与 `insulator` 条目。
- 浏览器打开 `/corridor` 上传 `sample_road.jpg`（GSD 5.0、buffer_m 8.0）：状态“完成 · 已登记 svc-0004”，指标“事件总数 32 / 严重 4 · 关注 3 · 提示 25 / 最大等级 critical / 缓冲模式 GSD 米制（假设）/ 图像质量 正常 / 人工复核 必需”。

### 轨道 A ZIP 批量（`POST /api/corridor/inspect_batch`）

请求体为原始 ZIP（`application/zip`、`application/x-zip-compressed` 或 `application/octet-stream`），走廊多边形与参数放在查询串（URL 编码）：

```bash
POLY='%5B%5B0.37%2C0.0%5D%2C%5B0.54%2C0.0%5D%2C%5B0.61%2C0.55%5D%2C%5B0.58%2C1.0%5D%2C%5B0.27%2C1.0%5D%2C%5B0.42%2C0.55%5D%5D'
curl -s -X POST -H 'Content-Type: application/zip' --data-binary @corridor_frames.zip \
  "http://127.0.0.1:8000/api/corridor/inspect_batch?corridor_polygon=$POLY&gsd_cm_per_px=5.0&buffer_m=8.0&conf=0.25&include_annotated=1" \
  | python3 -m json.tool | head -40
```

查询参数：`corridor_polygon`（JSON 数组的 URL 编码，3–64 个 `0..1` 点，校验规则同单图接口）、`gsd_cm_per_px`、`buffer_m`、`buffer_ratio`、`conf`（均可选）、`include_annotated=1`（可选，返回标注图 ZIP）。未提供 `corridor_manifest.json` 时 `corridor_polygon` 必填，所有帧共用该多边形与缓冲参数；提供 manifest 时这些查询参数降级为默认值，可与 manifest 混用。

**逐图 manifest（`corridor_manifest.json`）**：ZIP 根目录可放一个 ≤64 KB 的 JSON manifest，支持两种等价写法：

1. `items` 数组（与离线 `inspect_batch.py --manifest` / `demo/batch_manifest.json` 相同结构）：每项 `image` 指定 ZIP 内图片文件名，`corridor`（或 `corridor_polygon`）为归一化多边形，可带 `gsd_cm_per_px` / `buffer_m` / `buffer_ratio` / `conf`；`id` / `line_id` / `tower_span` / `source` / `note` 等上下文字段会被接受但仅在服务响应外使用（返回里不保留）。
2. `images` 对象：`{"defaults": {...}, "images": {"sample_road.jpg": {"corridor_polygon": [...], "gsd_cm_per_px": 4.0, "buffer_m": 6.0, "conf": 0.30}}}`；`defaults` 可提供整批默认多边形与参数。

优先级：**单图配置 > manifest.defaults > 查询参数 > 服务默认值**；显式为 `null` 的参数视为未配置。文件名按 basename 归一化匹配，重复文件名或重复 manifest 键返回 400 `invalid_manifest`；未知图片名忽略并记录在 `manifest.unknown_images`，单图配置非法只记该图失败（`ok:false`）不中断整批；manifest 顶层/字段结构非法返回 400 `invalid_manifest`，超过 64 KB 返回 413 `manifest_too_large`。成功项额外返回 `config_source`（`query` / `manifest_defaults` / `manifest_image`），顶层返回 `manifest` 摘要（`used` / `file` / `entries` / `matched` / `unknown_images` / 可选 `name`）；含 manifest 时顶层 `corridor.mode = "per_image_manifest"`，逐图实际几何以 `items[].corridor` 为准。ZIP 规则与绝缘子批量一致：内存解压、跳过目录/隐藏文件/`__MACOSX`/非图片扩展名、最多 50 张、ZIP ≤ 32 MB、解压总量 ≤ 128 MB、单张 ≤ 8 MB；坏图记为 `ok: false` 失败项（`error` / `message`），不中断整批，整批仍返回 HTTP 200；每张成功图照常登记复核台账（`track="corridor"`）并返回 `review_id`。

响应字段：`track: "corridor"`、`weights`、`corridor`（`polygon_norm`、`mode`、`buffer_ratio`、`buffer_m`、`gsd_cm_per_px`）、`operating_point`、`manifest`、`totals`（`images`、`processed`、`failed`、`with_target`、`critical`、`no_target`、`events`、`events_critical`、`events_warn`、`events_info`、`annotated_files`）、`items`（成功项含 `review_id`、`summary`、`corridor`（含 `buffer_px`）、`image_size`、`image_quality`、`operating_point`、`config_source`；失败项含 `error` / `message` / 可选 `config_source`）、`human_review_required: true`、`scope_note`；`include_annotated=1` 时额外返回 `annotated_zip_b64`（`<stem>_annotated.jpg`）。

实测（真实双轨服务，ZIP = `sample_road.jpg` / `sample_road_b.jpg` / `sample_road_c.jpg` + `broken.jpg` 坏图 + `notes.txt` + `__MACOSX/._sample_road.jpg`，1,342,287 字节；默认多边形，GSD=5.0、buffer_m=8.0、conf=0.25、`include_annotated=1`）：`totals = images 4 / processed 3 / failed 1 / with_target 3 / critical 3 / no_target 0 / events 85 / events_critical 10 / events_warn 10 / events_info 65 / annotated_files 3`；`broken.jpg` 为 `invalid_image`，`notes.txt` 与 `__MACOSX` 被跳过；标注图 ZIP 含 3 张 `*_annotated.jpg`；台账登记 3 条走廊条目（`items 3 / corridor_items 3 / corridor_with_target 3 / critical 3`）。逐图：`sample_road.jpg` 32 事件（4/3/25）与单图实测一致；`sample_road_c.jpg` 30 事件（2/3/25）与使用其自身多边形的既有批量演示一致；`sample_road_b.jpg` 23 事件（4/4/15），多于既有批量演示用其自身多边形得到的 22 事件（3/7/12）——原因是批量接口让所有帧共用同一多边形，不是模型或阈值变化。

![轨道 A 走廊 ZIP 批量检测截图](service_corridor_batch_screenshot.png)

逐图 manifest 实测（真实双轨服务；ZIP = `corridor_manifest.json`（即 `demo/batch_manifest.json`）+ 三张样例图，1,342,619 字节；不传查询参数、`include_annotated=1`）：`manifest = used true / file corridor_manifest.json / entries 3 / matched 3 / unknown_images [] / name demo_sortie_3_frames`，`totals = images 3 / processed 3 / failed 0 / events 84 / events_critical 9 / events_warn 13 / events_info 62 / annotated_files 3`；逐图 `sample_road.jpg svc-0001` 32（4/3/25）、`sample_road_b.jpg svc-0002` 22（3/7/12）、`sample_road_c.jpg svc-0003` 30（2/3/25），每张 `config_source = manifest_image`、`buffer_px = 160.0`。与离线 `demo/batch/batch_report.json` 三张图的事件数、分级计数与多边形逐项一致；对比共享查询多边形批量，`sample_road_b.jpg` 从 23（4/4/15）恢复为 22（3/7/12）。截图见 `docs/service_corridor_manifest_screenshot.png`（页面清空上方多边形，仅依赖 ZIP 内 manifest；截图台账编号 0004–0006 来自此前 API 实测，逻辑相同）。

![轨道 A 走廊 ZIP 逐图 manifest 批量截图](service_corridor_manifest_screenshot.png)



轨道 A 相关错误码：`track_disabled`（503，未配置 `--corridor-weights` 时访问 `/corridor`、`/api/corridor/inspect` 或 `/api/corridor/inspect_batch`）、`invalid_corridor`（400，多边形点数/形状/坐标非法，或无 manifest 且批量查询缺少/无法解析 `corridor_polygon`）、`invalid_manifest`（400，ZIP 根目录 `corridor_manifest.json` 结构/字段非法、重复、JSON 解析失败或同时存在多个）、`manifest_too_large`（413，manifest 超过 64 KB）、`invalid_gsd` / `invalid_buffer`（400）、`invalid_image_b64`（400）、`invalid_json`（400）、`invalid_query`（400，批量查询数字参数非法）、`empty_zip` / `invalid_zip` / `too_many_images` / `zip_too_large`（400/400/413/413，同绝缘子批量）、`unsupported_media_type`（415）、`payload_too_large`（413，JSON 超过 12 MB、ZIP 超过 32 MB 或解码图片超过 8 MB）。`serve_insulator.py` 单轨入口未配置轨道 A 时，上述三个路径返回 503 `track_disabled`。

## 接口（绝缘子单轨入口 `serve_insulator.py`）

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | 单文件上传页（含复核台账面板，内联 CSS/JS） |
| `GET` | `/health` | 健康检查：`status`、`weights`、`max_upload_bytes`、`max_batch_upload_bytes`、`max_batch_images`、`review_items`、`endpoints` |
| `POST` | `/api/inspect`（别名 `/inspect`） | 请求体为图片二进制（`image/*` 或 `application/octet-stream`）；可选查询参数 `conf`、`critical_conf`、`name`（仅作展示文件名，取 basename 并截断到 80 字符） |
| `POST` | `/api/inspect_batch`（别名 `/inspect_batch`） | 请求体为 ZIP 压缩包（`application/zip`、`application/x-zip-compressed` 或 `application/octet-stream`）；可选查询参数 `conf`、`critical_conf`、`include_annotated=1`；在内存中解压并逐张推理，单张失败不中断整批 |
| `GET` | `/api/reviews` | 复核台账列表（最新在前）与 `totals`；支持 `status` / `track` / `q` / `limit` / `offset` 筛选分页，响应增加 `selection` |
| `POST` | `/api/reviews/{id}/status` | 更新复核状态：JSON 请求体 `{"status": "verified", "note": "可选备注"}`；`status` 仅允许 `pending` / `verified` / `flagged`，请求体上限 8192 字节 |
| `GET` | `/api/reviews/export` | 导出复核台账 JSON（`Content-Disposition: attachment`），字段兼容统一复核单 `review_queue` 条目 |
| `GET` | `/api/reviews/export.csv` | 按 `status` / `track` / `q` 筛选导出 CSV（UTF-8 BOM、`text/csv; charset=utf-8`、`Content-Disposition: attachment; filename="service_reviews.csv"`） |

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST \
  -H 'Content-Type: image/jpeg' \
  --data-binary @018.jpg \
  'http://127.0.0.1:8000/api/inspect?conf=0.35&name=018.jpg' \
  | python3 -m json.tool | head -40

curl -s -X POST -H 'Content-Type: application/zip' \
  --data-binary @batch.zip \
  'http://127.0.0.1:8000/api/inspect_batch?conf=0.35' \
  | python3 -m json.tool | head -40

curl -s http://127.0.0.1:8000/api/reviews

curl -s -X POST -H 'Content-Type: application/json' \
  -d '{"status":"verified","note":"人工复核确认缺陷候选"}' \
  http://127.0.0.1:8000/api/reviews/svc-0001/status

curl -s http://127.0.0.1:8000/api/reviews/export -o service_review_export.json
```

成功响应（HTTP 200）主要字段：

- `review_id`：本次推理在本地复核台账中的编号（如 `svc-0001`），同时出现在 `POST /api/inspect` 响应与 `GET /api/reviews`
- `image_name`：经清洗的展示文件名（空时台账回退为 `<review_id>.jpg`）
- `model`：权重名、`imgsz`、`conf`、`iou`、类别映射
- `image_size`、`image_quality`：分辨率/拉普拉斯清晰度/曝光指标与提示（规则性提示）
- `summary`：`defect_count`、`critical_count`、`warn_count`、`insulator_count`、`max_defect_confidence`、`max_level`
- `defect_events` / `insulator_events`：`confidence`、`bbox_px`、`risk_score`、`level`
- `annotated_image_b64`：JPEG 标注图 Base64（本地演示直接返回，未做对象存储；不写入复核台账）
- `human_review_required: true` 与 `scope_note`

### ZIP 批量接口

`POST /api/inspect_batch` 只接受 `.jpg/.jpeg/.png/.bmp/.webp` 条目，跳过目录、隐藏文件（基名以 `.` 开头）、`__MACOSX` 与非图片扩展名；按 ZIP 条目路径排序处理，只把文件基名用作 `image`。限制：ZIP ≤ 32 MB（`max_batch_upload_bytes`）、最多 50 张图片（`max_batch_images`）、解压后声明/读取总量 ≤ 128 MB、单张 ≤ 8 MB；ZIP 只在内存中解压，不落盘。每张成功图片照常登记复核台账并返回 `review_id`；单张解码/推理失败写入 `ok: false`、`error`、`message`，整批仍返回 HTTP 200（全失败也会以 `totals.failed` 体现）。

批量响应字段：`weights`、`operating_point`、`totals`（`images` / `processed` / `failed` / `with_defect` / `critical` / `normal` / `annotated_files`）、`items`（成功项含 `review_id`、`summary`、`image_size`、`image_quality`；失败项含 `ok: false`、`error`、`message`）、`human_review_required: true`、`scope_note`；当 `include_annotated=1` 时额外返回 `annotated_zip_b64`（ZIP 内为 `<stem>_annotated.jpg`，Base64 内联，适合小批量下载；不写入复核台账）。

复核台账条目字段（`GET /api/reviews` 的 `items` 与导出 `review_queue` 共用）：`track="insulator"`、`id`、`review_id`、`image`、`level`（`critical` / `warn` / `none`）、`issue`、`score`（最高缺陷置信度 × 100，无缺陷为 0）、`metric_label`、`detail`、`defect_count`、`critical_count`、`warn_count`、`insulator_count`、`max_defect_confidence`、`image_quality`（仅 `status` 与 `warning_codes`）、`operating_point`、`weights`、`review_status`、`review_note`、`inspected_at`、`updated_at`、`human_review_required`。导出文件还包含 `report_type="service_review_ledger"`、`source`（服务名、权重、`persistence: memory_only|json_file`、`max_items`）、`totals`（`items` / `pending` / `verified` / `flagged` / `with_defect` / `critical` / `normal`）与 `scope_note`。

错误响应为 `{"error": code, "message": ...}`：

| HTTP | `error` | 触发条件 |
|---|---|---|
| 400 | `empty_image` / `invalid_image` | 空请求体 / 无法解码图片 |
| 400 | `invalid_query` / `invalid_conf` / `invalid_critical_conf` | 查询参数非数字；`conf` 不在 `(0,1]`；`critical_conf < conf` |
| 400 | `invalid_zip` / `empty_zip` | 无法解析 ZIP / ZIP 中没有可处理的图片条目 |
| 400 | `invalid_corridor` / `invalid_gsd` / `invalid_buffer` / `invalid_image_b64` | 轨道 A 多边形或参数非法 / Base64 非法 |
| 400 | `invalid_manifest` | ZIP 根目录 `corridor_manifest.json` 结构/字段/JSON 非法或重复 |
| 400 | `invalid_json` / `invalid_review_status` / `invalid_note` | 复核状态请求体不是 JSON 对象 / 缺少或非法 `status` / `note` 超 200 字符或非字符串 |
| 411 | `length_required` | 缺少 `Content-Length` |
| 413 | `payload_too_large` | 图片超过 8 MB、ZIP 超过 32 MB、复核状态请求体超过 8192 字节，或 ZIP 内单张图片超过 8 MB（后者在批量响应的 `items` 中标记失败项） |
| 413 | `too_many_images` / `zip_too_large` / `manifest_too_large` | ZIP 中图片超过 50 张 / 解压后总大小超过 128 MB / `corridor_manifest.json` 超过 64 KB |
| 415 | `unsupported_media_type` | 图片 `Content-Type` 不是 `image/*` / `application/octet-stream`；ZIP 不是 `application/zip` / `application/x-zip-compressed` / `application/octet-stream`；复核状态接口不是 `application/json` |
| 404 | `not_found` / `review_not_found` | 未知路径 / 未知复核编号 |
| 503 | `track_disabled` | 轨道 A 未配置权重时访问 `/corridor`、`/api/corridor/inspect` 或 `/api/corridor/inspect_batch` |
| 500 | `inference_failed` / `batch_failed` / `ledger_write_failed` / `encode_failed` | 推理内部异常 / 批量内部异常 / 复核台账写盘失败 / 标注图编码失败（不泄漏堆栈给客户端） |

## 延迟与并发基准（`benchmark_service.py`）

`benchmark_service.py` 是客户端视角基准：先向 `/health` 确认服务与权重，再各预热 1 次单图请求（不计入统计），随后按并发档位对 `POST /api/corridor/inspect` 与 `POST /api/inspect` 各发 N 个请求，记录成功/失败数、最近秩 p50/p95、均值、wall time 与 rps，输出 JSON（`docs/service_bench.json`）。

```bash
python3 benchmark_service.py --base-url http://127.0.0.1:8768 \
  --corridor-image demo/sample_road.jpg --corridor-config corridor.example.json \
  --insulator-image /path/to/018.jpg --requests 8 --concurrency 1,2,4 \
  --out docs/service_bench.json
```

实测（4 vCPU 主机 CPU、客户端与服务在同一台机器；走廊输入 `sample_road.jpg` 479,237 字节 + 默认多边形 + GSD 5.0 / buffer 8.0，绝缘子输入 `018.jpg` 196,003 字节 / conf 0.35；每端点每档 8 个请求，全部 HTTP 200、0 错误）：

| 并发 | 走廊 p50 / p95 (ms) | 走廊 rps | 绝缘子 p50 / p95 (ms) | 绝缘子 rps |
|---|---|---|---|---|
| 1 | 201.8 / 259.0 | 4.63 | 80.0 / 128.6 | 10.90 |
| 2 | 302.7 / 394.4 | 6.36 | 131.2 / 237.2 | 12.95 |
| 4 | 454.5 / 598.5 | 7.54 | 215.1 / 386.4 | 13.57 |

解读与边界：服务用线程锁串行调用预测器，但 HTTP 读写、JSON/Base64 编解码与图像质量检查在锁外，所以并发从 1 提到 4 时总吞吐只小幅上升（走廊约 1.6×、绝缘子约 1.24×），远非线性扩展，而 p50 延迟约涨到 2.3–2.7×——并发主要换来排队。每档仅 8 个请求、单次运行，且两次实测波动明显（5 请求/档时走廊 c=1 p50 150.2 ms、c=4 p50 598.9 ms；8 请求/档为 201.8 / 454.5 ms），因此这些数字只用于量级与趋势判断，不是 SLA 或生产容量规划；客户端与服务共享同一台 4 vCPU 主机，结果不代表 Jetson/瑞芯微等边缘设备。

## 本地实测

用 `cplid_y11n_640.onnx` 启动服务（`--review-log /tmp/svc_review_ledger.json`），浏览器上传、`curl` 与重启验证结果：

| 输入 | `review_id` | HTTP | `defect_count` | `max_level` | `insulator_count` | 质量提示 |
|---|---|---|---|---|---|---|
| `018.jpg`（真值 1 框，基线模型 2 框） | `svc-0001` | 200 | 2 | critical | 1 | ok |
| `036.jpg`（已知漏检） | `svc-0002` | 200 | 0 | none | 1 | ok |
| `0071.jpg`（正常图） | `svc-0003` | 200 | 0 | none | 1 | ok |
| 非图片字节 | — | 400 | — | — | — | `invalid_image` |
| 浏览器再次上传 `018.jpg` | `svc-0004` | 200 | 2 | critical | 1 | ok |

复核台账实测：

- `curl` 把 `svc-0001` 标为 `verified`、备注“人工复核确认缺陷候选”；浏览器把 `svc-0002` 标为 `flagged`、备注“局部遮挡需复拍”；`svc-0003` / `svc-0004` 保持 `pending`。
- 停止并重启服务后读取 `GET /api/reviews`，4 条记录及状态/备注全部从 JSON 文件恢复；导出 `totals` 为 `items=4, pending=2, verified=1, flagged=1, with_defect=2, critical=2, normal=2`。
- 浏览器点击“导出复核 JSON”触发下载，内容与 `GET /api/reviews/export` 一致（`report_type=service_review_ledger`）。

ZIP 批量实测：用含 `018.jpg`、`036.jpg`、`0071.jpg`、`broken.jpg`（非图片字节）、`notes.txt`、`__MACOSX/._018.jpg` 的 ZIP（约 1.03 MB）调用 `POST /api/inspect_batch?conf=0.35&include_annotated=1`：

- `totals = images 4 / processed 3 / failed 1 / with_defect 1 / critical 1 / normal 2 / annotated_files 3`；`notes.txt` 与 `__MACOSX` 条目被跳过。
- 成功项：`0071.jpg`（`svc-0001`，0 defect）、`018.jpg`（`svc-0002`，2 defect / critical）、`036.jpg`（`svc-0003`，0 defect，仍漏检）；失败项 `broken.jpg` 返回 `ok: false, error: invalid_image`，整批 HTTP 200。
- `annotated_zip_b64` 解码后含 `0071_annotated.jpg`、`018_annotated.jpg`、`036_annotated.jpg` 三张 JPEG；复核台账只登记 3 条成功记录，不含失败项。
- 浏览器上传同一 ZIP：面板显示“完成：处理 3 / 4，失败 1，缺陷图 1，严重 1，正常 2”，台账自动刷新为 3 条待复核。

与批量入口在相同 `conf=0.35` 下口径一致；`036` 仍漏检、`018` 仍多框，说明服务化没有偷偷改变模型行为。服务本身不提升精度，只是增加可调用的应用接口与轻量复核登记。

## 在线复核单导入服务台账

在线统一复核单（`demo/sortie_report/index.html`，站点 `https://1ouxilisi.github.io/powerline/`）的工具栏提供「导入服务台账 JSON」按钮、「示例服务台账」下载链接与导入状态文字。导入对象是本地双轨服务 `GET /api/reviews/export` 导出的 `service_review_ledger` JSON（含 `report_type`、`source`、`totals`、`review_queue`）。

- **校验**：浏览器 `JSON.parse` 后要求 `report_type === "service_review_ledger"` 且 `review_queue` 为数组；否则在状态区显示“导入失败：需要服务导出的 service_review_ledger JSON（含 review_queue）”或“不是合法 JSON”，队列不变。
- **映射**：每条按 `track`（`corridor` → 轨道 A / 绝缘子 `insulator` → 轨道 B）与 `review_id` 生成行 `data-track` / `data-id`，`data-origin="service"`，`data-initial-status` 取导出的 `review_status`（非法值回退 `pending`）；缩略图列写“本地服务条目 / 无在线标注图”，来源列显示轨道徽章、`detail` 与 `review_note`（如有），中间列为 `review_id` / `issue`、`score` / `metric_label`、状态下拉框与“服务台账”。全部用 `document.createElement` + `textContent` 构建，不把导入内容拼进 HTML。
- **去重与追加**：按 `track:id` 与现有行（含静态演示行和已导入行）判重，重复或缺少 `review_id` 的条目跳过；导入条目追加在静态队列末尾，不重排原有 6 条演示项。状态区显示“已导入服务台账 N 条（跳过 M 条重复或无效）· 仅本页浏览器内显示”。
- **交互兼容**：表格用事件委托监听 `change`，导入行与静态行一样可改状态、受状态/轨道组合筛选，并参与进度统计、重置和导出；导出 `items` 每项新增 `origin`（`demo` 或 `service`），其余字段不变。
- **边界**：导入完全在浏览器 `FileReader`/内存中完成，不上传服务器、不写回服务端台账；导入行不提供在线标注图与原始报告链接；其分数/等级仍沿用导出时口径（两轨不同数据集，不可比）。

仓库内 `demo/sortie_report/service_review_export.example.json`（站点 `powerline/service_review_export.example.json`）是真实导出示例：双轨服务 PT 权重下，`POST /api/corridor/inspect_batch` 上传 3 张走廊样例（默认多边形、GSD 5.0、buffer 8.0）得到 85 事件（`svc-0001/0002/0003`），`POST /api/inspect?conf=0.35` 上传 `018.jpg`（2 defect，critical 0.8596 → `svc-0004`）与 `0071.jpg`（0 defect → `svc-0005`）；随后把 `svc-0001` / `svc-0004` 标为 `verified`、`svc-0002` 标为 `flagged` 并写备注后导出。导出汇总：`items 5 / pending 2 / verified 2 / flagged 1 / corridor_items 3 / insulator_items 2 / with_defect 1 / normal 1 / corridor_with_target 3 / critical 4`。Playwright 本地实测该示例：初始 6 行 → 导入后 11 行（5 行 `data-origin="service"`，状态依次为 `svc-0005 pending`、`svc-0004 verified`、`svc-0003 pending`、`svc-0002 flagged`、`svc-0001 verified`），进度 `已复核 2 / 11 · 存疑 1`；轨道 A 筛选可见 6 行；把 `svc-0005` 改为存疑后进度 `已复核 2 / 11 · 存疑 2`；导出 11 项含 5 条 `origin=service` 且保留 `svc-0005` 的最新状态；重复导入 0 新增 / 跳过 5；非法文件报错且行数保持 11。该示例只验证“服务台账导出 → 在线复核页导入/筛选/标记/再导出”链路，不代表真实工单或现场验收。

## 复核台账筛选、分页与 CSV 导出

`GET /api/reviews` 在不带查询参数时保持原有行为（全部条目、最新在前、全局 `totals`）。可选查询参数：

- `status`：`pending` / `verified` / `flagged`，其他值返回 400 `invalid_review_status`。
- `track`：`corridor` / `insulator`，非法值返回 400 `invalid_query`。
- `q`：最长 200 字符，小写子串匹配 `review_id` / `id` / `track` / `image` / `issue` / `detail` / `review_note` / `review_status`。
- `limit`：1–200 的整数；`offset`：非负整数（默认 0）。非法或越界返回 400 `invalid_query`。

响应保留全局 `totals`，并新增：`selection = {"matched", "returned", "offset", "limit", "filters": {"status", "track", "q"}}`；`matched` 为筛选后总数，`returned` 为当前页条数，`items` 为分页后的条目。

`GET /api/reviews/export.csv` 接受同样的 `status` / `track` / `q` 过滤条件（忽略 `limit` / `offset`，导出所有匹配行），响应为带 UTF-8 BOM 的 CSV，列为 `review_id, track, review_status, review_note, image, level, issue, score, metric_label, detail, event_count, defect_count, critical_count, warn_count, info_count, weights, inspected_at, updated_at`。单元格以 `= + - @`、制表符或回车开头时前置单引号，防止表格软件公式注入；含逗号/换行/引号的值按 CSV 标准加引号。接口同样校验 `status`/`track`/`q`，错误码同上。

上传页复核台账面板新增筛选栏（状态下拉、轨道下拉、关键词输入、筛选/重置）、“导出筛选 CSV”按钮和 `#filter-summary` 计数（如 `筛选匹配 3 条，显示 3 条`）；修改状态或导入回写后刷新列表时保留当前筛选条件。实测（真实双轨服务，预加载示例 5 条台账）：`GET /api/reviews?track=corridor&q=目标` 返回 `svc-0001/0002/0003`，`selection.matched = 3 / returned = 3`，全局 `totals = items 5 / pending 2 / verified 2 / flagged 1`；`GET /api/reviews/export.csv?track=corridor&status=flagged` 返回 2 行（表头 + `svc-0002`），含 BOM 与 `Content-Disposition: attachment; filename="service_reviews.csv"`；Playwright 截图见 `docs/service_review_filter_screenshot.png`。

**边界**：筛选在单进程内存/单文件台账上做线性扫描，适合最多 100 条本地演示记录，不是数据库查询、全文检索或分页游标；CSV 只是台账字段导出，不包含标注图，也不是审计导出或正式报表。

## 复核 JSON 回写服务台账（`POST /api/reviews/import` + `apply_review_export.py`）

统一复核单导出的 `review_state_*.json`（`{"items":[{"track":"insulator","id":"svc-0001","status":"verified"}]}`）可回写本地服务台账，形成“服务台账 → 在线复核页 → 回写服务台账”的闭环：

1. **上传页按钮**：服务端复核台账面板点击“导入复核 JSON”，浏览器读取文件并 `POST /api/reviews/import`，状态区显示匹配/变更/未知/无效数量并刷新台账。
2. **离线脚本**：`python3 apply_review_export.py --service-export service_review_export.json --review-export review_state_demo_sortie.json --out service_review_export.updated.json`；输出保持 `service_review_ledger` 结构，重算 `totals` 并写入 `review_import` 摘要。

规则：只更新已存在的服务条目（按 `track`+`id` 匹配；未提供 track 时仅在 id 唯一时匹配）；未知条目与非法状态/备注/轨道只计数跳过，不中断其他条目；payload 结构非法返回 400 `invalid_review_import`。状态和备注都未变化的条目幂等计为 `unchanged`，不更新时间戳；浏览器导出不含 `note` 时保留服务端原备注，显式传 `note` 时按 ≤200 字校验覆盖。接口要求 `application/json`、请求体 ≤262144 字节，返回 `applied / changed / unchanged / skipped_unknown / skipped_invalid / applied_ids / unknown_ids / invalid_entries / totals`；`/health` 的 endpoints 包含 `review_import`；错误码 415/411/413/400。

实测（ONNX 单轨 3 条台账 `018/0071/036`；给 `svc-0001` 先写备注“人工备注：疑似破损”）：通过网页导入含 `svc-0001 verified`、`svc-0002 flagged`、`svc-9999 flagged` 的浏览器导出文件，页面显示“导入完成：匹配 2 条（变更 2，未知 1，无效 0）”，台账刷新为 `共 3 条 · 待复核 1 · 已复核 1 · 存疑 1`，`svc-0001` 状态为 `verified` 且备注保留；重复导入同一文件 `changed=0`；离线 CLI 合并同一文件得到相同 totals 与 `review_import` 摘要；截图 `docs/service_review_import_screenshot.png`。**边界**：仍无鉴权、多用户、审计日志或并发写协调，仅用于本地演示的状态回写；不会创建新条目，也不修改图片或分数，不是正式工单或现场验收记录。

## 轨道 A 走廊代理评估（`evaluate_corridor.py`）

在线报告页 `https://1ouxilisi.github.io/powerline/eval/`，原始 JSON `docs/corridor_val_eval.json`。完整 VisDrone val 548 张按文件名分为 `train_seen` 300（旧训练子集，来自同一 val，泄漏对照）、`legacy_val` 100（旧验证/模型选择）与 `clean_holdout` 148（唯一干净留出，主口径）。评估 conf 0.001 / NMS IoU 0.7 / max_det 300 / imgsz 960；AP 由本仓库 `powerline_inspect/corridor_eval.py` 纯 numpy 实现（class-aware 贪心匹配 + 101 点插值）。走廊事件使用合成固定居中竖向带 + GSD 5.0 cm/px、buffer 8.0 m 假设，真值事件由 GT 框以 confidence=1.0 过同一套规则，按 IoU 0.5 匹配。

主口径 clean_holdout（148 张，GT 9788 框）：PT mAP50 0.2682 / mAP50-95 0.1552，工作点（conf 0.25 / IoU 0.5）P/R/F1 0.583/0.436/0.499，走廊事件 P/R/F1 0.613/0.426/0.503（TP 2878 / FP 1818 / FN 3879）；ONNX 0.2726 / 0.1585、0.581/0.440/0.501、0.609/0.431/0.505（2913 / 1871 / 3844）。train_seen PT 0.3297 / 0.1990、事件 F1 0.551，all_images PT 0.3026 / 0.1795、事件 F1 0.533——全量数字含 300 张训练重叠，只用于展示泄漏会抬高多少，不作为泛化指标。clean_holdout 148 张全部有 ≥1 个 GT 事件，图像级命中 148/148 不具区分度；合成走廊不是真实线路，结果不代表现场泛化。

```bash
python3 evaluate_corridor.py --images-dir <VisDrone_dataset>/images/val --labels-dir <VisDrone_dataset>/labels/val \
  --train-images-dir <uav2>/ds/images/train --legacy-val-images-dir <uav2>/ds/images/val \
  --weights <uav_y11n_960_v31_best.pt> <uav_y11n_960_v31.onnx> --out docs/corridor_val_eval.json
python3 build_corridor_eval_report.py --report docs/corridor_val_eval.json --out-dir demo/sortie_report/eval
```

## 轨道 B 鲁棒性压力测试（`evaluate_insulator_robustness.py`）

在线报告页 `https://1ouxilisi.github.io/powerline/robustness/`，原始 JSON `docs/cplid_robustness.json`。在 CPLID val 170 张（50 缺陷图 + 120 正常图）上固定 ONNX 运行点 640 / conf 0.35 / critical_conf 0.50 / NMS IoU 0.7，对图像施加 9 种确定性合成退化（clean、亮度 ×0.65/×1.35、对比度 ×0.60、高斯模糊 σ=1.0/2.0、JPEG Q30、0.5× 降采样再放大、高斯噪声 σ=12），缺陷框与 50 个 GT defect 框做 IoU 0.5 贪心匹配。clean 基线 48/50 缺陷图、0/120 正常图误报、49 个预测 defect 框 = 48 TP + 1 FP + 2 FN（框 F1 0.970，漏检 036/055，FP 来自 018）；最差缺陷图召回为 σ=2 模糊 46/50（0.920，漏检 022/036/174/211），最差框 F1 为 JPEG Q30 0.951（48 TP / 3 FP / 2 FN）；9 个条件下正常图均 0 误报。耗时 4 vCPU 主机 CPU ONNX Runtime 单进程合计 120.4 s（含读图与扰动生成）。这是同一批验证图上的合成退化敏感度，不是现场雨雾/跨相机泛化，也不是鲁棒性训练；样本量小（50 张缺陷图），不能据此宣称鲁棒性达标或调整运行点。

```bash
python3 evaluate_insulator_robustness.py --onnx <cplid_y11n_640.onnx> --out docs/cplid_robustness.json
python3 build_insulator_robustness_report.py --report docs/cplid_robustness.json --out-dir demo/sortie_report/robustness
```

## 单测与边界

`tests/test_service.py` 用假预测器覆盖 18 项测试（单图服务 3 项、ZIP 批量 3 项、HTTP 12 项：健康检查与页面、单图与错误码、404、复核台账 HTTP 流程、复核状态错误路径、复核导入 HTTP 流程与错误路径、筛选/搜索/分页与页面控件、CSV 导出、筛选参数校验、批量 HTTP 流程、批量错误路径）；`tests/test_review_ledger.py` 10 项覆盖编号/裁剪/字段、状态与备注校验、导出 schema 与汇总、文件持久化恢复与续号、损坏日志拒绝、文件名清洗、复核 JSON 导入合并/幂等/备注保留与离线导出合并、台账筛选分页顺序、CSV BOM/列与公式注入转义；`tests/test_onnx_model.py` 4 项覆盖 ONNX 路径的 letterbox/预处理、YOLO11 输出解码与分类别 NMS、坐标反映射与错误形状（纯 numpy/cv2，不需要 onnxruntime）；`tests/test_service_bench.py` 3 项覆盖最近秩百分位/汇总、走廊请求体构造与本地假 HTTP 服务的成功/错误统计（不加载权重）；`tests/test_corridor_service.py` 13 项覆盖轨道 A 归一化/GSD 两种模式、参数与 Base64 校验、ZIP 批量（成功/坏图/跳过项/标注图 ZIP/阈值过滤/容量与参数校验）、逐图 `corridor_manifest.json`（`items` 离线兼容格式、`defaults + images` 格式、优先级、缺多边形与非法单图失败、结构校验/重复/超 64 KB、HTTP manifest-only 上传）、双轨共享台账 HTTP 流程（`/corridor`、`/api/corridor/inspect`、`/api/corridor/inspect_batch`、`/api/reviews`、状态更新、导出 `source.tracks`）与未配置轨道 A 时的 503/415/400 错误路径。全部不依赖权重；`tests/test_corridor_eval.py` 5 项覆盖 YOLO 标签解析与 IoU、class-aware 贪心匹配、AP/mAP 与工作点指标、低分过滤以及走廊事件匹配与空图误报（不加载权重）；`tests/test_robustness.py` 4 项覆盖合成扰动确定性/不改写输入、图像级与缺陷框级指标（完美/漏检/误报/重复框）、相对 clean 差值与最差条件汇总（不加载权重）。项目共 100 项单测可在无权重环境运行。

不包含 / 不声称：

- 不做鉴权、限流、TLS、HTTPS、多模型路由或请求队列；模型调用锁串行化，单张本地演示够用，不是高并发方案。
- 复核台账是单进程、单文件的轻量记录（可关闭落盘），不是多用户工单系统：无用户隔离、无并发写协调、无审计日志、无数据库、无通知/派单；多实例共享同一文件也不在支持范围。
- `annotated_image_b64` 与批量 `annotated_zip_b64` 直接内联在 JSON 中，适合本地演示；生产应改为对象存储 URL 或异步任务；台账不保存标注图 base64。ZIP 批量在内存中逐张同步推理，单批上限 50 张，不是流式或分布式批处理，整批期间会占用相应内存；压缩包内仅按扩展名筛图，坏图作为失败项返回。
- 精度边界与轨道 B 相同：CPLID 验证集 170 张、缺陷含合成图像、无独立测试集，不能外推现场泛化；960 输入误报增加；切片融合实验存在 overlap 敏感问题，默认服务不启用融合。
- 主机 CPU 实测，不是 Jetson / 瑞芯微等边缘设备部署。