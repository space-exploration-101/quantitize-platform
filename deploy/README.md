# Deploy — Web + API

工作目录：`quantitize-platform` 根目录（本文件所在目录的上一级）。

本机 `docker.io` 不含 Compose / Buildx。已在 `~/.docker/cli-plugins/` 安装 user-local `docker-compose`（v2.32.4）和 `docker-buildx`。

流水线 / 补丁 / 编排设计说明见：[`../pipeline/FLOW.md`](../pipeline/FLOW.md)（M2–M3）。

## API 环境包

API Dockerfile 使用 **`ywang/yolo-gray1-quant:ultralytics-8.3.98-v6`**（1 通道 Gray1）。
先查[运行身份与归档](../docs/evidence/runtime/2026-12-03-h200-source-sync.md)。如果此基础标签缺失，
不能直接从 Dockerfile 重建当前 API 镜像。恢复使用匹配的归档镜像和宿主挂载，不以重新构建代替。
若已取得并核验基础镜像及依赖，仅在独立构建环境尝试，不覆盖生产镜像。

旧 21GB conda 打包方式（`yolov8_env.tar.gz` + extra build-context）仅作历史参考，见仓库内 `deploy/Dockerfile.api` 更早版本 / 镜像标签 `pre-gray1-20260910`。

检查：

```bash
docker run --rm quantitize-platform-api:latest \
  /opt/ywang/yolo-runtime/bin/python -c \
  "import ultralytics, fastapi; print(ultralytics.__version__); print(fastapi.__version__)"
docker run --rm quantitize-platform-api:latest \
  /opt/ywang/yolo-runtime/bin/python pipeline/verify_runner.py
```

## 打包 Web 镜像

```bash
cd /home/rs/wrs/onnxviewe/quantitize-platform
docker build -f deploy/Dockerfile.web -t quantitize-platform-web:latest .
```

或用 compose：

```bash
docker compose -f deploy/docker-compose.web.yml build
```

## 启动服务（Web + API）

可按 [`.env.example`](.env.example) 设置 Compose 变量，生产 `.env` 不进 Git。
如使用 `deploy/.env`，调用 Compose 时显式传 `--env-file deploy/.env`。模板的 GPU UUID 是占位符。

在 5090 等新宿主机上，将 `TASK_SCRATCH_HOST_PATH` 设为已创建的 SSD 绝对路径，
默认要求该盘有 150 GiB 空闲。首次运行 Pose21 可设 `PT_EVAL_BATCH_SIZE=1`，
再按实际显存峰值调整。使用归档镜像时，校验并导入两份 TAR 后执行：

```bash
docker compose --env-file deploy/.env -f deploy/docker-compose.yml config --quiet
docker compose --env-file deploy/.env -f deploy/docker-compose.yml up -d --no-build --pull never
```

Compose 默认使用 API 镜像 `quantitize-platform-api:latest`（`--build` 只重建 Web）。Web 通过服务名 `http://quantitize-api:8000` 访问 API。

启动前必须把 `GPU_DEVICE_ID` 设置为管理员分配的单卡 UUID、卡号或 MIG UUID；不再向容器暴露全部 GPU。推荐使用 UUID，避免设备序号变化：

```bash
cd /home/rs/wrs/onnxviewe/quantitize-platform
export GPU_DEVICE_ID=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
docker compose -f deploy/docker-compose.yml up -d --build
```

GPU readiness 默认策略：空闲显存至少 24576 MiB、当前利用率不高于 90%，每 15 秒轮询一次。资源不足时 API 和 Web 仍保持健康，任务进入 `waiting_gpu`，达到门槛后才自动运行。按实际 golden task 峰值可覆盖：

```bash
export GPU_MIN_FREE_MIB=24576
export GPU_MAX_UTILIZATION_PERCENT=90
export GPU_READY_POLL_SECONDS=15
```

如使用 `1g.18gb` MIG，必须依据实测峰值调低 `GPU_MIN_FREE_MIB`。仅在诊断场景下才设置 `GPU_READINESS_REQUIRED=0` 绕过门禁。

端口：宿主机 **8088** → Web 8080，**8000** → API 8000。`WEB_DEMO_MODE=0`。

浏览器：http://127.0.0.1:8088/ （局域网 http://10.2.26.132:8088 ）。

禁止：`docker compose down -v`（会误伤命名卷；本编排用的是宿主机绑定挂载，停服务用普通 `down`）。

仅排查前端、不连后端时才设 `WEB_DEMO_MODE=1`，或用 `docker-compose.web.yml` 单启 Web。

换端口示例：`PORT=8090 API_PORT=8001 docker compose -f deploy/docker-compose.yml up -d`

## 按任务选择 ONNX CPU 或 GPU

网页「新建量化任务」中的设备选项适用于标定推理、ONNX 评测和软件回环。默认 CPU。PT 评测仍由 PyTorch 使用 GPU。选择随任务保存，重试沿用原选择。换设备比较时新建任务，保留两份结果。

用已恢复的 API 镜像构建 CUDA 12 版。Dockerfile 校验预编译 wheel 的 SHA-256，使用 ORT GPU 1.29.0 的原生 CUDA 内核和原 1.24.3 Python 量化模块，并禁用 PTX JIT。

```bash
docker build -f deploy/Dockerfile.api-cuda -t quantitize-platform-api:ort-cuda12 .
```

离线环境已导入并核验同版本、同 CUDA 12 构建的 ORT 镜像时，可用 `--build-arg CUDA_RUNTIME_IMAGE=<镜像标签>` 复用运行时层。构建仍从 `BASE_IMAGE` 安装原量化模块。

在本机 `deploy/.env` 设置 `QUANTITIZE_API_IMAGE=quantitize-platform-api:ort-cuda12`。确认 worker 空闲后更新服务。网页和 API 都应使用当前工作区源码。

```bash
docker compose --env-file deploy/.env -f deploy/docker-compose.yml config --quiet
docker compose --env-file deploy/.env -f deploy/docker-compose.yml up -d --no-build --pull never
curl -fsS http://127.0.0.1:8000/api/worker
```

当 `onnx_cuda_available` 为 `true` 时网页启用 GPU 选项。CUDA 会话初始化失败会使 GPU 任务报错，可新建 CPU 任务。若需要整个服务回到原运行时，将 `QUANTITIZE_API_IMAGE` 改回 `quantitize-platform-api:latest` 并重新应用 Compose。

API 可在两种任务创建表单中传 `onnx_device=cpu` 或 `onnx_device=cuda`。旧任务和省略该字段的 API 调用沿用原环境设置，包括 `QUANTIZE_CALIBRATION_PROVIDER` 和 KPTS 的 `KPTS_ORT_PROVIDER`。镜像身份可通过 `KPTS_RUNTIME_IMAGE_ID` 注入运行记录。

新任务默认跳过 W8A16 的 MinMax 激活标定，标定集可留空。提供标定集时仍可用第一张图做逐层误差诊断。需要复现标定流程时，在网页选择「启用（用于对照）」或在任务创建 API 传 `minmax_calibration=true`，并提供标定集。旧任务的配置缺少该字段时会继续执行标定。

## 查看日志

```bash
docker compose -f deploy/docker-compose.yml logs -f --tail=100
docker compose -f deploy/docker-compose.yml logs --tail=100 quantitize-api
docker compose -f deploy/docker-compose.yml logs --tail=100 quantitize-web
```

## 容器状态

```bash
docker compose -f deploy/docker-compose.yml ps
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready
curl -fsS http://127.0.0.1:8000/api/gpu
curl -fsS http://127.0.0.1:8088/health
```

`/health` 是服务存活检查，不会因 GPU 繁忙而失败；`/ready` 是 GPU 资源门禁，资源不足时返回 HTTP 503。

进入容器：

```bash
docker exec -it quantitize-platform-api bash
docker exec -it quantitize-platform-web bash
```

## 停止 / 删除

```bash
# 不要加 -v
docker compose -f deploy/docker-compose.yml down
```
