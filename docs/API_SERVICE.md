# 本地 HTTP 推理服务（绝缘子缺陷检测）

> 定位：把轨道 B 的 ONNX / PyTorch 权重包成本地可调用的 HTTP 服务、上传页与单进程复核台账，用于远程调试、演示和“模型 → 应用 → 复核记录 → 导出”接口验证。**不是生产服务**：无鉴权、无 HTTPS、无任务队列、非多用户工单系统，所有结果仍要求人工复核。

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

浏览器打开 `http://127.0.0.1:8000/` 即为上传页：选图 → 设 `conf` → 点击“开始检测” → 显示模型标注图、缺陷/绝缘子计数、质量状态与 JSON 摘要；下方是服务端复核台账，可修改待复核 / 已复核 / 存疑状态、填写可选备注（≤200 字符）并导出复核 JSON。页面无外链资源。

![本地上传页截图](service_screenshot.png)

带服务端复核台账的页面（上传 `018.jpg` 后，台账含 4 条记录：1 条已复核、1 条存疑、2 条待复核）：

![上传页与复核台账截图](service_review_screenshot.png)

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | 单文件上传页（含复核台账面板，内联 CSS/JS） |
| `GET` | `/health` | 健康检查：`status`、`weights`、`max_upload_bytes`、`review_items`、`endpoints` |
| `POST` | `/api/inspect`（别名 `/inspect`） | 请求体为图片二进制（`image/*` 或 `application/octet-stream`）；可选查询参数 `conf`、`critical_conf`、`name`（仅作展示文件名，取 basename 并截断到 80 字符） |
| `GET` | `/api/reviews` | 复核台账列表（最新在前）与 `totals` |
| `POST` | `/api/reviews/{id}/status` | 更新复核状态：JSON 请求体 `{"status": "verified", "note": "可选备注"}`；`status` 仅允许 `pending` / `verified` / `flagged`，请求体上限 8192 字节 |
| `GET` | `/api/reviews/export` | 导出复核台账 JSON（`Content-Disposition: attachment`），字段兼容统一复核单 `review_queue` 条目 |

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST \
  -H 'Content-Type: image/jpeg' \
  --data-binary @018.jpg \
  'http://127.0.0.1:8000/api/inspect?conf=0.35&name=018.jpg' \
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

复核台账条目字段（`GET /api/reviews` 的 `items` 与导出 `review_queue` 共用）：`track="insulator"`、`id`、`review_id`、`image`、`level`（`critical` / `warn` / `none`）、`issue`、`score`（最高缺陷置信度 × 100，无缺陷为 0）、`metric_label`、`detail`、`defect_count`、`critical_count`、`warn_count`、`insulator_count`、`max_defect_confidence`、`image_quality`（仅 `status` 与 `warning_codes`）、`operating_point`、`weights`、`review_status`、`review_note`、`inspected_at`、`updated_at`、`human_review_required`。导出文件还包含 `report_type="service_review_ledger"`、`source`（服务名、权重、`persistence: memory_only|json_file`、`max_items`）、`totals`（`items` / `pending` / `verified` / `flagged` / `with_defect` / `critical` / `normal`）与 `scope_note`。

错误响应为 `{"error": code, "message": ...}`：

| HTTP | `error` | 触发条件 |
|---|---|---|
| 400 | `empty_image` / `invalid_image` | 空请求体 / 无法解码图片 |
| 400 | `invalid_query` / `invalid_conf` / `invalid_critical_conf` | 查询参数非数字；`conf` 不在 `(0,1]`；`critical_conf < conf` |
| 400 | `invalid_json` / `invalid_review_status` / `invalid_note` | 复核状态请求体不是 JSON 对象 / 缺少或非法 `status` / `note` 超 200 字符或非字符串 |
| 411 | `length_required` | 缺少 `Content-Length` |
| 413 | `payload_too_large` | 图片超过上传上限（默认 8 MB）或复核状态请求体超过 8192 字节 |
| 415 | `unsupported_media_type` | 图片 `Content-Type` 不是 `image/*` / `application/octet-stream`；或复核状态接口不是 `application/json` |
| 404 | `not_found` / `review_not_found` | 未知路径 / 未知复核编号 |
| 500 | `inference_failed` / `ledger_write_failed` / `encode_failed` | 推理内部异常 / 复核台账写盘失败 / 标注图编码失败（不泄漏堆栈给客户端） |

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

与批量入口在相同 `conf=0.35` 下口径一致；`036` 仍漏检、`018` 仍多框，说明服务化没有偷偷改变模型行为。服务本身不提升精度，只是增加可调用的应用接口与轻量复核登记。

## 单测与边界

`tests/test_service.py` 用假预测器覆盖服务层 8 项测试（成功响应与标注图可解码、`conf` 过滤、错误码、HTTP `GET /health` / `GET /`、`POST /api/inspect` 与 400 错误、404、复核台账 HTTP 流程、复核状态错误路径）；`tests/test_review_ledger.py` 6 项覆盖编号/裁剪/字段、状态与备注校验、导出 schema 与汇总、文件持久化恢复与续号、损坏日志拒绝、文件名清洗。全部不依赖权重；项目共 57 项单测可在无权重环境运行。

不包含 / 不声称：

- 不做鉴权、限流、TLS、HTTPS、多模型路由或请求队列；模型调用锁串行化，单张本地演示够用，不是高并发方案。
- 复核台账是单进程、单文件的轻量记录（可关闭落盘），不是多用户工单系统：无用户隔离、无并发写协调、无审计日志、无数据库、无通知/派单；多实例共享同一文件也不在支持范围。
- `annotated_image_b64` 直接内联在 JSON 中，适合本地演示；生产应改为对象存储 URL 或异步任务；台账不保存标注图 base64。
- 精度边界与轨道 B 相同：CPLID 验证集 170 张、缺陷含合成图像、无独立测试集，不能外推现场泛化；960 输入误报增加；切片融合实验存在 overlap 敏感问题，默认服务不启用融合。
- 主机 CPU 实测，不是 Jetson / 瑞芯微等边缘设备部署。