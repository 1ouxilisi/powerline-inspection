# 本地 HTTP 推理服务（绝缘子缺陷检测）

> 定位：把轨道 B 的 ONNX / PyTorch 权重包成本地可调用的 HTTP 服务与上传页，用于远程调试、演示和“模型 → 应用”接口验证。**不是生产服务**：无鉴权、无 HTTPS、无任务队列、无复核状态持久化，所有结果仍要求人工复核。

## 启动

```bash
python3 serve_insulator.py \
  --weights /path/to/cplid_y11n_640.onnx \
  --host 127.0.0.1 --port 8000 \
  --imgsz 640 --conf 0.35 --critical-conf 0.50
```

启动时加载一次权重并做一次 640×640 预热；本地 ONNX 首次加载 + 预热约 8 秒（含 ONNX Runtime 初始化，4 vCPU 主机 CPU），之后复用同一模型实例。服务仅用 Python 标准库 `http.server.ThreadingHTTPServer`，不引入 Web 框架；推理调用在进程内用锁串行化。

浏览器打开 `http://127.0.0.1:8000/` 即为上传页：选图 → 设 `conf` → 点击“开始检测” → 显示模型标注图、缺陷/绝缘子计数、质量状态与 JSON 摘要。页面无外链资源。

![本地上传页截图](service_screenshot.png)

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | 单文件上传页（内联 CSS/JS） |
| `GET` | `/health` | 健康检查：`status`、`weights`、`max_upload_bytes`、`endpoints` |
| `POST` | `/api/inspect` | 请求体为图片二进制（`image/*` 或 `application/octet-stream`）；可选查询参数 `conf`、`critical_conf` |

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST \
  -H 'Content-Type: image/jpeg' \
  --data-binary @018.jpg \
  'http://127.0.0.1:8000/api/inspect?conf=0.35' \
  | python3 -m json.tool | head -40
```

成功响应（HTTP 200）主要字段：

- `model`：权重名、`imgsz`、`conf`、`iou`、类别映射
- `image_size`、`image_quality`：分辨率/拉普拉斯清晰度/曝光指标与提示（规则性提示）
- `summary`：`defect_count`、`critical_count`、`warn_count`、`insulator_count`、`max_defect_confidence`、`max_level`
- `defect_events` / `insulator_events`：`confidence`、`bbox_px`、`risk_score`、`level`
- `annotated_image_b64`：JPEG 标注图 Base64（本地演示直接返回，未做对象存储）
- `human_review_required: true` 与 `scope_note`

错误响应为 `{"error": code, "message": ...}`：

| HTTP | `error` | 触发条件 |
|---|---|---|
| 400 | `empty_image` / `invalid_image` | 空请求体 / 无法解码图片 |
| 400 | `invalid_query` / `invalid_conf` / `invalid_critical_conf` | 查询参数非数字；`conf` 不在 `(0,1]`；`critical_conf < conf` |
| 411 | `length_required` | 缺少 `Content-Length` |
| 413 | `payload_too_large` | 超过上传上限（默认 8 MB） |
| 415 | `unsupported_media_type` | `Content-Type` 不是 `image/*` 或 `application/octet-stream` |
| 404 | `not_found` | 未知路径 |
| 500 | `inference_failed` | 推理内部异常（不泄漏堆栈给客户端） |

## 本地实测

用 `cplid_y11n_640.onnx` 启动服务，浏览器上传与 `curl` 调用结果：

| 输入 | HTTP | `defect_count` | `max_level` | `insulator_count` | 质量提示 |
|---|---|---|---|---|---|
| `018.jpg`（真值 1 框，基线模型 2 框） | 200 | 2 | critical | 1 | ok |
| `036.jpg`（已知漏检） | 200 | 0 | none | 1 | ok |
| `0071.jpg`（正常图） | 200 | 0 | none | 1 | ok |
| 非图片字节 | 400 | — | — | — | `invalid_image` |

与批量入口在相同 `conf=0.35` 下口径一致；`036` 仍漏检、`018` 仍多框，说明服务化没有偷偷改变模型行为。服务本身不提升精度，只是增加可调用的应用接口。

## 单测与边界

`tests/test_service.py` 用假预测器覆盖服务层 6 项测试（成功响应与标注图可解码、`conf` 过滤、错误码、HTTP `GET /health` / `GET /`、`POST /api/inspect` 与 400 错误、404），不依赖权重；全部 49 项单测可在无权重环境运行。

不包含 / 不声称：

- 不做鉴权、限流、TLS、HTTPS、多模型路由或请求队列；模型调用锁串行化，单张本地演示够用，不是高并发方案。
- 不持久化复核状态或工单；复核仍由统一复核单的浏览器 `localStorage` / 导出 JSON 完成。
- `annotated_image_b64` 直接内联在 JSON 中，适合本地演示；生产应改为对象存储 URL 或异步任务。
- 精度边界与轨道 B 相同：CPLID 验证集 170 张、缺陷含合成图像、无独立测试集，不能外推现场泛化；960 输入误报增加；切片融合实验存在 overlap 敏感问题，默认服务不启用融合。
- 主机 CPU 实测，不是 Jetson / 瑞芯微等边缘设备部署。