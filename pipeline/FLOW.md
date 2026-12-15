# Pipeline 设计与运行手册

面向接手者：先建立架构心智模型，再按步骤跑通一条 job。  
覆盖 **patches / engine / runner**（M2–M3）。Web 见 `apps/web`，API 见 M4。

---

## 1. 架构一眼看懂

```text
浏览器 → apps/web（展示）
            ↓ HTTP
       apps/api（接单 / worker）          ← M4
            ↓ subprocess
       pipeline/runner（05_runner 编排）  ← M3
            ↓ subprocess
       pipeline/engine（量化 / 抽 bin）   ← M2
            ↑
       patches/（ORT 量化补丁）           ← M2
```

| 目录 | 职责 | GPU |
|------|------|-----|
| `patches/` | 热替换 ORT 的 `quant_utils`、`conv` | 间接 |
| `pipeline/engine/` | pt→量化 onnx→层 bin→合并 | 是 |
| `pipeline/runner/` | 按 job 调引擎 + 评测 + 打包 | 是 |
| `data/` | `shared_data` / `output_data`（数据，不进镜像） | — |
| `apps/web` | 页面 | 否 |
| `apps/api` | HTTP + 启流水线 | 调 runner |

**路径单一事实来源：** `pipeline/script_registry.py`  
（`PLATFORM_ROOT`、`ENGINE_DIR`、`RUNNER_DIR`、`DATA_DIR`、`OUTPUT_DATA_ROOT`、`SHARED_DATA_ROOT`；`QUANTITIZE_DIR` 仅为兼容别名＝产品根。）

子进程环境（`runner/_lib/env.py`）：

- 解释器：强制 conda `yolov8`（可用 `YOLOV8_PYTHON` 覆盖）
- `PYTHONPATH`：`runner/_lib` + `pipeline/` + `engine/`
- 不要把旧 `quantitize/` 放进 `PYTHONPATH`

### Isaac Sim 污染（常见报错）

若 shell 里曾 `source` 过 Isaac Sim，会出现类似：

- `No module named 'numpy.core._multiarray_umath'`
- cv2/numpy 路径落在 `.../isaac-sim/.../pip_prebundle/...`

原因：Isaac 的 **cp311** prebundle 被写进了 `PYTHONPATH`，把 yolov8（cp39）的包盖住了。

**立刻可用：**

```bash
unset PYTHONPATH
# 或
env -u PYTHONPATH $PY pipeline/runner/07_validate_input.py --job-dir "$JOB"
```

Runner 脚本在 `bootstrap_platform_script()` 里也会自动剔除 `isaac-sim` 相关路径；仍建议日常跑 pipeline 时保持 `PYTHONPATH` 干净。

---

## 2. Job 目录约定

当前 Gray1 量化 ABI 为 `images` / FLOAT16 / NCHW `[1,1,1280,1280]`，
Pose 输出为 `[1,4+nc+6,34000]`。量化入口检查 ONNX 输入 ABI，PT 导出前检查首个卷积为单通道。
`passthrough` 与 `color_to_gray` 只改变取灰方式，不改变模型的通道数。

默认根：`data/output_data/<task_id>/`（可用环境变量 `OUTPUT_DATA_ROOT`）。

```text
job_config.json          # 任务配置（onnx_name、预处理、nc…）
input/
  model.pt
  cali/                  # 校准图或共享数据集链接（启用 MinMax 时必需）
  test/images/           # 1280×1280 单通道评测图
  test/labels/           # 同名 YOLO Pose 标签，按 1280 画布归一化
  test/fpga_images/      # 可选的同名 1000×1000 无黑边板测源图
workspace/               # 量化 onnx、bin、all_bin
fpga_test_pack/          # FPGA 侧视测包
results/                 # pt_eval / onnx_eval / fpga_input_roundtrip_eval
logs/<step>.log          # 全量 runner 写入
manifest.json            # 流水线状态
*_quantized_bundle.zip   # 最终交付包
```

部署启用 `TASK_SCRATCH_ROOT` 时，`workspace/` 可位于 scratch。历史任务的 `fpga_test_pack/` 也可能位于 scratch，
不要根据任务目录拼出实际绝对路径。成功任务在 ZIP 验证后才清理 scratch，失败时先复制并校验
`failure_artifacts`。本次核对的生产挂载和镜像恢复边界见 [H200 同步清单](../docs/evidence/runtime/2026-12-03-h200-source-sync.md)。

路径由 `JobConfig`（`runner/_lib/job_config.py`）拼出，例如：

| 属性 / 方法 | 路径 |
|-------------|------|
| `model_pt` | `input/model.pt` |
| `cali_dir` | `input/cali` |
| `fp16_onnx()` | `workspace/<onnx_name>_fp16.onnx` |
| `quantized_onnx()` | `workspace/<onnx_name>.onnx` |
| `output_onnx()` | `workspace/<onnx_name>_output.onnx` |
| `layer_bin_dir()` | `workspace/bin` |
| `all_bin_dir()` | `workspace/all_bin` |
| `bundle_zip_path()` | `<job_id>_quantized_bundle.zip` |

共享集：`data/shared_data/`（`SHARED_DATA_ROOT` 可覆盖）。  
从旧树灌数时设 `QUANTITIZE_LEGACY_DIR`，再跑 `09_bootstrap_shared_datasets.py`（只读旧目录）。

### Pose21 图像准备与交付

以同一张 **1000×1000、8bit、单通道、无黑边**的图为源，按用途准备两路输入。

| 用途 | 从 1000×1000 图开始 | 文件位置 |
|---|---|---|
| 下游 FPGA 实机测试 | 双线性放大到 2000×2000，满量程映射到 12bit 后打包。每两像素 3 字节，每行 4096 字节，包含 3000 字节有效数据和 1096 字节末尾补零。 | 原图可放 `input/test/fpga_images/`，完成后取 `fpga_test_pack/bins/` 和 `source_1000/` |
| 标定和软件直接评测 | 四周各补 140 像素黑边，得到 1280×1280 灰度 PNG。框中心及可见关键点从有效画面像素坐标各加 140，框宽高不变，再按 1280 归一化为 YOLO Pose 标签。 | `input/test/images/`、`input/test/labels/`，启用 MinMax 时另用 `input/cali/` |

用共享集或上传 ZIP 创建任务时，两路图片使用相同的文件名主干。平台要求无边图与带边图的中央 `[140:1140, 140:1140]` 逐像素一致。已有带边评测集时可以省略 `fpga_images/`。制包先核实四边各 140 像素为零，再取中央区域。

下游使用 `fpga_test_pack/labels.json` 中的 1000 有效画面像素坐标。`manifest.json` 对应每张测试图、无边源图和 BIN，并记录校验值。平台使用 `labels_1280.json` 的模型输入坐标。模型部署文件在 `<job_id>_quantized_bundle.zip`，图像测试包独立保存在任务目录。

复现 Orange 的 `20261102_21类目标_计算单元` 批次时，以 `5-image_bin/png/`、`5-image_bin/image_bin/` 和 `5-image_bin/json/labels.json` 作为正式交付的对照。该批次的旧 `fpag_test/image_bin/` 按带黑边的 1280 整图放大，保留用于历史追溯。

---

## 3. Patches（量化为何能跑出「项目定制」结果）

系统 ORT 仍来自 `yolov8`；项目只替换：

- `patches/onnxruntime/quantization/quant_utils.py`
- `patches/onnxruntime/quantization/operators/conv.py`

引擎脚本开头会：

1. `_pin_stdlib_platform` — 避免本地包挡住标准库 `platform`
2. `_load_local_onnxruntime_modules` / `_setup_local_onnxruntime` — 注入上述补丁

冒烟：

```bash
cd /home/rs/wrs/onnxviewe/quantitize-platform
/home/rs/miniconda3/envs/yolov8/bin/python pipeline/verify_patches.py
```

---

## 4. 完整 Pipeline

新建 KPTS v1 任务在 `pt_eval` 后运行 `onnx_fp32_eval`。从同一份原始 PT 用
`half=False` 独立导出 FP32 ONNX，按任务的 ONNX 设备选择评估同一测试集。CUDA
阶段关闭 TF32，结果记录在 `results/onnx_fp32_eval/`。FP32 与 PT 比较，FP16
与 FP32 和 PT 比较。FP16 仍从原始 PT 用 `half=True` 导出并作为量化输入，
部署 ZIP 收录各阶段的精度结果及量化部署模型。

编排入口：`runner_core.run_full_pipeline` ← `05_runner.py`。  
`manifest.json` 中的步骤名如下（顺序固定）。

| # | manifest | 程序 | 层 |
|---|----------|------|----|
| 0 | （可选） | `07_validate_input.py` | runner |
| 1 | `pt_eval` | `01_pt_eval.py` | runner |
| 1a | `onnx_fp32_eval`（新 KPTS v1 任务） | `engine/quantitize.py --export-fp32-only` → `02_onnx_eval.py --model-role fp32` | engine + runner |
| 2 | `quantize` | `engine/quantitize.py` | engine |
| 3 | `onnx_eval` | `02_onnx_eval.py`（`direct`） | runner |
| 4 | `fpga_test_pack` | `04_generate_fpga_test_pack.py` | runner |
| 5 | `fpga_input_roundtrip_eval` | `02_onnx_eval.py`（`fpga_side_view`） | runner |
| 6 | `generate_bin` | `engine/check_certain_layer_multi.py` | engine |
| 7 | `merge_bin` | `01_rename_wt` → `02_merge_wt` → `03_rename_bn` → `04_merge_bn` | engine |
| 8 | `bundle` | `06_bundle.py` | runner |

```text
validate?
    → pt_eval
    → onnx_fp32_eval（新 KPTS v1）
    → quantitize.py
    → onnx_eval (direct)
    → fpga_test_pack
    → onnx_eval (fpga_side_view)   # manifest: fpga_input_roundtrip_eval
    → check_certain_layer_multi
    → rename/merge WT + BN
    → bundle
```

引擎侧特殊层：`special_layer_processors.py`、`L02_*_bin_process.py`。  
辅助：`creat_bin.py`、`png_bin_converter.py`、`grayscale_preprocess.py`。

---

## 5. 如何逐步运行（推荐在独立副本上）

### 5.1 环境变量

在 **`quantitize-platform` 根目录** 执行。下面以已隔离副本为例  
（勿直接改旧 `quantitize/output_data/...`）：

```bash
cd /path/to/quantitize-platform
export PY="${YOLOV8_PYTHON:-/opt/ywang/yolo-runtime/bin/python}"
export JOB=data/output_data/independent_example
# 示例 job：onnx_name=example_pose，preprocess_mode=passthrough
```

一键全流程（会覆盖该 job 下 workspace/results/logs/manifest 等）：

```bash
$PY pipeline/runner/05_runner.py --job-dir "$JOB"
```

### 5.2 逐步命令与预期产物

#### 第 0 步 — 输入检校（建议先跑）

```bash
$PY pipeline/runner/07_validate_input.py --job-dir "$JOB"
```

**预期：** exit 0；写出检校报告（如 `input_validation.json`）；`model.pt`、cali/test 数量与标签配对合理。

#### 第 1 步 — `pt_eval`

```bash
$PY pipeline/runner/01_pt_eval.py --job-dir "$JOB"
```

**预期：** `$JOB/results/pt_eval/`；全量 runner 时还有 `$JOB/logs/pt_eval.log`。

#### 第 2 步 — `quantize`（最耗时，需 GPU）

```bash
$PY pipeline/engine/quantitize.py \
  "$JOB/workspace" \
  example_pose \
  "$JOB/input/model.pt" \
  --cali-dir "$JOB/input/cali" \
  --preprocess-mode passthrough
```

当前 W8A16 只量化 Conv 权重。通过网页或 API 创建的新任务默认跳过 MinMax 激活标定，测试集照常用于评测。直接运行上面的命令仍执行标定，可加 `--skip-minmax-calibration` 跳过。跳过时若在任务标定目录提供了图片，第一张仍用于逐层误差诊断。

导出逐层 BIN 时，若没有配置探针且找不到标定图，流水线使用测试集的第一张图片运行探针推理。部署权重和偏置仍来自量化 ONNX 的常量。

启用 MinMax 时按以下顺序查找标定目录。

1. `--cali-dir`
2. 环境变量 `QUANTITIZE_CALI_DIR`
3. 标准 job 布局：`workspace` 同级的 `input/cali`
4. 遗留回退：`pipeline/engine/cali_data`（若存在）

`--preprocess-mode` 只影响校准图怎么变成灰度，**量化模型输入始终是 1 通道** `[1,1,1280,1280]` FP16：

- `passthrough`：已是灰度或 R-only 时取强度（3 通道取 R），不跑 BGR2GRAY
- `color_to_gray`：彩图用 OpenCV BGR2GRAY

旧别名 `rgb` / `grayscale_uniform` / `grayscale_r_channel` / `gray1` 会映射到 `color_to_gray`。resize 和 /255 两种模式都会做。
**预期（`workspace/`）：**

| 文件 | 含义 |
|------|------|
| `example_pose_fp16.onnx` | FP16 中间模型 |
| `example_pose.onnx` | 量化模型（后续评测用） |
| `example_pose_output.onnx` | 抽 bin 用 output 模型 |

日志中应出现已加载 `patches/.../quant_utils.py` 与 `conv.py`。

#### 第 3 步 — `onnx_eval`（direct）

```bash
$PY pipeline/runner/02_onnx_eval.py \
  --job-dir "$JOB" \
  --model "$JOB/workspace/example_pose.onnx" \
  --input-mode direct \
  --batch-size 8
```

**预期：** `$JOB/results/onnx_eval/`。

#### 第 4 步 — `fpga_test_pack`

```bash
$PY pipeline/runner/04_generate_fpga_test_pack.py --job-dir "$JOB"
```

**预期：** `$JOB/fpga_test_pack/`，随任务输出保留，供单独交付。直接评测仍用 `test/images/` 的 1280×1280 图。板测 BIN 使用 `test/fpga_images/` 中同名的 1000×1000 Gray1 PNG（如有，须与测试图中央区域逐像素一致）。否则先校验测试图四边各 140 像素为零，再取中央 1000×1000。`source_1000/` 保存实际用于编码的无边图。`bins/` 采用双线性放大到 2000×2000、满量程 8bit→12bit 和 packed-U12 行布局，`side_view/` 保存解包后的 2000×2000 灰度图。

#### 第 5 步 — `fpga_input_roundtrip_eval`（输入回环）

```bash
$PY pipeline/runner/02_onnx_eval.py \
  --job-dir "$JOB" \
  --model "$JOB/workspace/example_pose.onnx" \
  --input-mode fpga_side_view \
  --batch-size 8
```

**预期：** `$JOB/results/fpga_input_roundtrip_eval/`。新测试包采用解包灰度图 2×2 平均降采样到 1000×1000，再补四周 140 像素送入 ONNX。历史包沿用原先的整图缩放。此阶段记录软件模拟结果，板端实测单独验收。API 兼容读取历史 `fpga_eval` 目录，恢复旧 manifest 时将旧阶段状态迁移到新名称；页面使用 API 返回的目录名加载样例图。

#### 第 6 步 — `generate_bin`

```bash
mkdir -p "$JOB/workspace/bin"
$PY pipeline/engine/check_certain_layer_multi.py \
  "$JOB/workspace/example_pose_output.onnx" \
  "$JOB/workspace/bin" --preprocess-mode passthrough
```

**预期：** `$JOB/workspace/bin/` 下大量层 `*_wt.bin` / `*_bn.bin`。

#### 第 7 步 — `merge_bin`（四个子程序）

```bash
SRC_BIN="$JOB/workspace/bin"
OUT_ALL="$JOB/workspace/all_bin"
RENAMED="$JOB/workspace/renamed_weights_bin"
mkdir -p "$OUT_ALL" "$RENAMED"

$PY pipeline/engine/01_rename_wt_files.py "$SRC_BIN" "$RENAMED" "$JOB/workspace/example_pose_output.onnx"
$PY pipeline/engine/02_merge_wt_files.py  "$RENAMED" "$OUT_ALL"
# runner 要求存在 ALL_WT.bin（若只有 ALL_wt.bin 会改名）
$PY pipeline/engine/03_rename_bn_files.py "$SRC_BIN" "$RENAMED"
$PY pipeline/engine/04_merge_bn.py        "$RENAMED" "$OUT_ALL"
```

**预期：** `$JOB/workspace/all_bin/ALL_WT.bin`，以及合并后的 BN 产物（如 `ALL_BN.bin`，以脚本实际输出为准）。

权重重命名步骤需要 ONNX 路径，以便 `L43_bin_process.py` 从图结构提取解码系数并生成 `T32_T32_L43_WT.bin`。预处理模式必须与任务配置一致，上例仅演示 `passthrough`，不能在其他模式任务中硬编码使用。

单图逐层 tensor 导出为独立工具，不自动进入八阶段任务或交付 ZIP；使用方法及 T32 布局见 [逐层导出说明](../docs/reference/LAYER_TRACE_EXPORT.md)。

#### 第 8 步 — `bundle`

```bash
$PY pipeline/runner/06_bundle.py --job-dir "$JOB"
```

**预期：** `$JOB/independent_example_quantized_bundle.zip`（及可能的 `README_bundle.md`）。

### 5.3 如何判断成功

1. 进程 exit code = 0  
2. 上表预期文件/目录出现或更新  
3. 全量 runner：`manifest.json` 中各 step 为 `"completed"`，总 `"status": "completed"`  
4. 失败先看 `$JOB/logs/<step>.log`（手跑可用 `tee` 自行落盘）

全量重跑预计数小时量级（量化 + 两轮评测最重）。

---

## 6. 冒烟与登记表（不跑完整量化）

```bash
cd /home/rs/wrs/onnxviewe/quantitize-platform
$PY=/home/rs/miniconda3/envs/yolov8/bin/python

$PY pipeline/verify_patches.py      # 补丁是否从 patches/ 加载
$PY pipeline/script_registry.py     # engine + runner 脚本路径
$PY pipeline/verify_runner.py       # bootstrap / JobConfig / PYTHONPATH
```

---

## 7. runner 目录速查

| 路径 | 作用 |
|------|------|
| `05_runner.py` | `--job-dir` 跑全流程 |
| `07_validate_input.py` | 上传/副本检校 |
| `01_pt_eval.py` / `02_onnx_eval.py` | PT / ONNX 评测 |
| `04_generate_fpga_test_pack.py` | FPGA 测包 |
| `06_bundle.py` | 打 zip |
| `08` / `09` / `10` | 样例 job、灌数据集、归档 |
| `_lib/runner_core.py` | 流水线编排实现 |
| `_lib/job_config.py` | 目录与文件名约定 |
| `_lib/env.py` | yolov8 子进程与环境 |
| `_lib/manifest.py` | 步骤状态 |

编号脚本开头统一：

```python
from bootstrap import bootstrap_platform_script
bootstrap_platform_script()
```

---

## 8. 与旧 `quantitize/` 的关系

- 旧目录**只读参考**；产品代码在 `quantitize-platform/`。  
- 旧 `quantitize/platform/*` ≈ 新 `pipeline/runner/*`；旧根目录引擎脚本 ≈ `pipeline/engine/`。  
- 测试请用 `data/output_data/` 下的**独立副本**（解引用 cali/test），避免覆盖旧产物。  
- 子进程 `PYTHONPATH` 已避开旧 `quantitize/`。

---

## 9. 建议阅读顺序

1. 本文 §1 → §2 → §4（架构、目录、步骤表）  
2. §5（对着副本逐步跑）  
3. `script_registry.py`  
4. `runner/_lib/runner_core.py`  
5. `runner/_lib/job_config.py`、`env.py`  
6. `engine/quantitize.py` 开头（补丁加载）

## 10. 版本化 KPTS v1 评价

`01_pt_eval.py` 支持任务配置中显式声明的 `evaluation_contract.profile=kpts_pixel_v1`。
未声明该字段的历史任务保持原来的框级评价路径；未知或不完整的显式合同会失败，不自动猜测标签语义。

该配置必须冻结标准 YOLO Pose 标签格式、完整类别表、两点编号、输入/模型哈希、net1280 坐标、目标关联、可见性和阈值。
公共数值定义见 `runner/_lib/kpts_metrics.py`，PT 接入见 `runner/_lib/kpts_pt_eval.py`。
关键点误差、覆盖率及 1/2/5 px 成功率位于 `summary.json` 的 `keypoint_metrics`，框级旧字段仅作辅助，`pixel_error` 仍表示框中心误差。
没有合格点时比率和误差为 null，不将缺失预测计为零误差；逐点明细写入 `keypoints_per_point.csv`。

仅重评 PT 时使用独立任务目录并执行：

```bash
$PY pipeline/runner/01_pt_eval.py --job-dir "$NEW_PT_JOB"
```

结果先写入 `results/pt_eval.partial`，全部完成后发布为 `results/pt_eval`；已有结果或未完成目录不覆盖。
单独 PT 入口不会执行量化或 FPGA 操作，也不会把旧任务结果自动改成新标准。

新建任务由测试集登记的 `evaluation_profile` 和 `label_schema` 决定标准；新上传 ZIP 必须含 `evaluation_metadata.json`。
历史格式显式登记为 `legacy_pose_kpt_center_v1`，既有缺失合同的任务继续旧路径。
标准格式的最小元数据例子如下（类别表必须完整，不能用省略号）：

```json
{"evaluation_profile":"kpts_pixel_v1","label_schema":"yolo_pose_normalized_v1","coordinate_space":"net1280_pixels","kpt_shape":[2,3],"nc":2,"class_names":{"0":"A","1":"B"},"keypoint_semantics_status":"label_index_only_pending_geographic_definition"}
```

新任务创建时冻结模型/图片/标签 SHA-256、类别表和评价合同，标记 `execution_scope=full_pipeline_v1`。
旧的 PT 专用合同没有该标记，仍不能用于全流程；不得原地改变已有结果的合同。
全流程在 ONNX 评价步骤依次生成 B（FP16 基线）和 C（量化模型），再评价 D（软件输入回环）。
A/B/C/D 均使用同一 GT 解析和逐点统计；B→A、C→B/A、D→C 比较保存在 `prediction_drift.json`。
漂移在共同有效点上按 GT 身份比较，另报全部合格点分母的覆盖/S@r 变化和排除原因；没有样本为 null。
量化后记录 `results/model_artifacts.json` 绑定源 PT 与两种 ONNX 的哈希，后续阶段检查该身份。
回环包 manifest 绑定合同与 source/side_view/bin 哈希，回环评价验证它们，结果不代表 FPGA 硬件验收。
旧离线 FPGA 脚本拒绝新版合同，防止用旧算法误报新版硬件通过。
网页提供 KPTS 主面板、全部红绿对照图和 CSV/原始预测下载；框中心误差与历史代理分数仍单独解释。
数值标准版本不自动代表业务通过，逐类地理语义、业务精度与量化退化门槛仍须另行确认。
KPTS ONNX 默认使用 CPUExecutionProvider；可显式配置 `KPTS_ORT_PROVIDER`，不可用时失败，不静默换 provider。

### PT 无预测

没有检测框且关键点张量也为空时，评估继续，保留有标注图像上的漏检与点覆盖分母。
框与关键点不匹配、或非空数据的形状错误仍会带图像名报错。运行时镜像身份应由部署环境
就地提供，不从 Git 复制生产身份文件。
