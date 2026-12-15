# Deploy — Web + API

以下命令在 `quantitize-platform` 仓库根目录执行。

启动服务需要 Docker Engine、Compose 和已配置的 NVIDIA Container Toolkit。构建镜像时再检查 Buildx。

数据流和任务编排见[流水线说明](../pipeline/FLOW.md)。

```bash
docker version
docker compose version
nvidia-smi -L
```

## 从归档恢复镜像

先按归档内的 `SHA256SUMS` 核验 API 和 Web 的 TAR，再使用 `docker load -i <镜像.tar>` 分别导入。用 `docker image ls` 确认导入的标签和 `deploy/.env` 中选用的镜像一致。H200 归档的文件名、镜像身份和校验值见[运行身份与归档](../docs/evidence/runtime/2026-12-03-h200-source-sync.md)。

## 独立重建 API 镜像

`Dockerfile.api` 的基础镜像是 `ywang/yolo-gray1-quant:ultralytics-8.3.98-v6`，包含已验证的 Gray1 单通道环境。`ywang/` 是镜像命名空间，`/opt/ywang/yolo-runtime/bin/python` 是镜像内的 Python 安装路径。运行容器时沿用现有路径，宿主机使用自己的账号、项目目录和数据挂载。

重建前先确认能取得该基础镜像和构建依赖，并在独立环境用新标签验收。归档恢复时直接使用匹配的 API 镜像及宿主挂载。旧的 `yolov8_env.tar.gz` 打包方式见 Git 历史和 `pre-gray1-20260910` 镜像标签。

## 打包 Web 镜像

```bash
docker build -f deploy/Dockerfile.web -t quantitize-platform-web:latest .
```

或用 compose：

```bash
docker compose --env-file deploy/.env -f deploy/docker-compose.web.yml build
```

## 启动服务（Web + API）

首次部署时按 [`.env.example`](.env.example) 创建本地 `deploy/.env`。下面所有 Compose 命令都显式加载这个文件。将 `GPU_DEVICE_ID` 填为管理员分配的单卡 UUID、卡号或 MIG UUID，优先使用 UUID。

在 5090 等新宿主机上，将 `TASK_SCRATCH_HOST_PATH` 设为已创建的 SSD 绝对路径，
默认要求该盘有 150 GiB 空闲。首次运行 Pose21 可设 `PT_EVAL_BATCH_SIZE=1`，
再按实际显存峰值调整。`TASK_SCRATCH_MIN_FREE_BYTES` 可以按本机已验证的作业峰值设置。使用已导入的镜像时，先检查实际选择的标签，再启动服务。

```bash
docker compose --env-file deploy/.env -f deploy/docker-compose.yml config --quiet
docker compose --env-file deploy/.env -f deploy/docker-compose.yml config --images
docker compose --env-file deploy/.env -f deploy/docker-compose.yml up -d --no-build --pull never
```

API 镜像由 `QUANTITIZE_API_IMAGE` 选择，缺省值为 `quantitize-platform-api:latest`。需要 ONNX CUDA 时，按下一节配置 `quantitize-platform-api:ort-cuda12`。Web 通过内部服务名 `http://quantitize-api:8000` 访问 API。

GPU readiness 默认策略：空闲显存至少 24576 MiB、当前利用率不高于 90%，每 15 秒轮询一次。资源不足时 API 和 Web 仍保持健康，任务进入 `waiting_gpu`，达到门槛后才自动运行。按实际 golden task 峰值可覆盖：

```bash
export GPU_MIN_FREE_MIB=24576
export GPU_MAX_UTILIZATION_PERCENT=90
export GPU_READY_POLL_SECONDS=15
```

如使用 `1g.18gb` MIG，必须依据实测峰值调低 `GPU_MIN_FREE_MIB`。仅在诊断场景下才设置 `GPU_READINESS_REQUIRED=0` 绕过门禁。

端口：宿主机 **8088** → Web 8080，**8000** → API 8000。`WEB_DEMO_MODE=0`。

在宿主机打开 `http://127.0.0.1:8088/`。从局域网访问时使用这台宿主机的实际地址和配置的 Web 端口。

禁止：`docker compose down -v`（会误伤命名卷；本编排用的是宿主机绑定挂载，停服务用普通 `down`）。

仅排查前端、不连后端时才设 `WEB_DEMO_MODE=1`，或用 `docker-compose.web.yml` 单启 Web。

换端口时修改 `deploy/.env` 中的 `PORT` 和 `API_PORT`，再使用上面的启动命令。

## 按任务选择 ONNX CPU 或 GPU

网页「新建量化任务」中的设备选项适用于 ONNX 评测、软件回环和手动启用的 MinMax 标定，默认 CPU。PT 评测由 PyTorch 使用 GPU。选择随任务保存，重试沿用原选择。换设备做对照时请新建任务。

已有核验通过的 `quantitize-platform-api:ort-cuda12` 镜像时，直接在 `deploy/.env` 中选用该标签。需要独立构建时，以已恢复的 API 镜像为基础。Dockerfile 校验预编译 wheel 的 SHA-256，使用 ORT GPU 1.29.0 的原生 CUDA 内核和原 1.24.3 Python 量化模块，并禁用 PTX JIT。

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
docker compose --env-file deploy/.env -f deploy/docker-compose.yml logs -f --tail=100
docker compose --env-file deploy/.env -f deploy/docker-compose.yml logs --tail=100 quantitize-api
docker compose --env-file deploy/.env -f deploy/docker-compose.yml logs --tail=100 quantitize-web
```

## 容器状态

```bash
docker compose --env-file deploy/.env -f deploy/docker-compose.yml ps
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready
curl -fsS http://127.0.0.1:8000/api/gpu
curl -fsS http://127.0.0.1:8088/health
```

`/health` 是服务存活检查，不会因 GPU 繁忙而失败；`/ready` 是 GPU 资源门禁，资源不足时返回 HTTP 503。

检查实际运行中的 API 镜像、Python 和 ONNX Runtime。

```bash
docker inspect --format '{{.Config.Image}}' quantitize-platform-api
docker compose --env-file deploy/.env -f deploy/docker-compose.yml exec -T quantitize-api \
  /opt/ywang/yolo-runtime/bin/python -c \
  'import onnxruntime as ort; print(ort.__version__); print(ort.get_available_providers())'
```

上面的 provider 列表用于查看镜像安装了哪些执行后端。实际可用性结合 `/ready` 和任务的 `run_metadata.json` 核对。

进入容器：

```bash
docker exec -it quantitize-platform-api bash
docker exec -it quantitize-platform-web bash
```

## 停止 / 删除

```bash
# 不要加 -v
docker compose --env-file deploy/.env -f deploy/docker-compose.yml down
```
