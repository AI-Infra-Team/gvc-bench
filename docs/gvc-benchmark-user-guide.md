# gvc-benchmark 用户使用文档

本文档面向第一次运行 `gvc-benchmark` 的用户。推荐用交互式方式启动：用户只需要输入 `gvc-benchmark`，然后按提示填写信息。

## 1. 当前支持的数据集

| 序号 | 数据集参数 | 评测类型 | 是否需要 VLM | 说明 |
| --- | --- | --- | --- | --- |
| 1 | `videomme` | 视频问答评测 | 是 | 对原视频和 GVC 重建视频分别跑 VideoMME，比较模型性能变化。 |
| 2 | `ultravideo` | 视频 caption 评测 | 否 | 只读取 UltraVideo 的 `v_1` 子集，GVC 重建后用 `eval_caption.py` 评测 caption 指标。 |
| 3 | `saco_veval` | 视频分割评测 | 否 | 对 SACo-VEval 做 GVC 重建，再用 SAM3 跑 segmentation 评测。 |

注意：这三类数据集不能混在同一次运行里评测。

## 2. 启动方式

进入仓库环境：

```bash
cd /public/fanyk1/gvc-bench
source .venv/bin/activate
export PATH=/public/fanyk1/gvc-bench/.venv/bin:$PATH
```

启动交互式配置：

```bash
gvc-benchmark
```

如果提示 `command not found`，使用完整路径：

```bash
/public/fanyk1/gvc-bench/.venv/bin/gvc-benchmark
```

## 3. 交互式输入说明

启动后会依次询问下面几项：

| 提示项 | 怎么填 | 示例 |
| --- | --- | --- |
| `username` | 用户名，用于区分输出目录。 | `fanyk` |
| `gvc_model_version` | 本次 GVC 模型或实验版本名。直接回车会使用当天日期。 | `v0616` |
| `dataset` | 通常会出现上下键菜单；选择数据集后按 Enter。菜单不可用时，输入编号或名称。 | `1`, `2`, `3`, `saco_veval` |
| `model preset` | 仅 `videomme` 会询问，选择 VLM 模型 preset。 | `1` 或 `qwen3-vl-8b` |
| `gvc_ckpt_path` | GVC checkpoint 路径。默认路径存在时可以直接回车。 | `/public/fanyk1/gvc-bench/GVC/checkpoints/distilled_f29_bfcanny.pt` |
| `gvc_gpu_ids` | GVC 重建阶段使用的 GPU。 | `0`, `0,1,2,3` |

数据集选择界面一般长这样：

![gvc-benchmark 交互式输入截图](images/gvc-benchmark-interactive.svg)

如果当前终端不支持菜单，会退回文本输入模式：

```text
Supported datasets:
  1. videomme - VideoMME video question answering (default)
  2. ultravideo - UltraVideo caption benchmark
  3. saco_veval - SACo-VEval segmentation benchmark
dataset number/name [videomme]:
```

## 4. 三个数据集分别怎么填

### 4.1 SACo-VEval

选择数据集时，在菜单里选中：

```text
saco_veval
```

然后按 Enter。文本输入模式下可以输入：

```text
3
```

或：

```text
saco_veval
```

推荐填写：

| 提示项 | 推荐输入 |
| --- | --- |
| `username` | 你的用户名，例如 `fanyk` |
| `gvc_model_version` | 当前实验版本，例如 `v0616` |
| `dataset` | `3` 或 `saco_veval` |
| `gvc_ckpt_path` | 默认路径正确时直接回车 |
| `gvc_gpu_ids` | `0,1,2,3` |

SACo-VEval 默认使用：

```text
SACo 数据集: /yuanc/Datasets/SACo-VEval
SAM3 模型:  /yuanc/Models/sam3
```

SACo-VEval 当前评测标注包含 343 个视频、2221 个 segmentation pair/task。

如果希望 SAM3 segmentation 阶段也用多卡，需要启动时额外带一个参数，然后继续按交互提示填写：

```bash
gvc-benchmark --sam3-gpu-ids 0,1,2,3
```

说明：

- `gvc_gpu_ids` 控制 GVC 重建用哪些 GPU。
- `--sam3-gpu-ids` 控制 SAM3 segmentation 用哪些 GPU。
- 裸 `gvc-benchmark` 当前只会交互询问 `gvc_gpu_ids`，不会单独询问 `sam3_gpu_ids`。

### 4.2 VideoMME

选择数据集时，在菜单里选中：

```text
videomme
```

然后按 Enter。文本输入模式下可以输入：

```text
1
```

或直接回车使用默认数据集 `videomme`。

VideoMME 会额外询问模型 preset：

```text
Supported pretrained model presets:
  1. qwen3-vl-8b
  2. qwen3-vl-30b-a3b
model preset number/name:
```

一般先输入：

```text
1
```

推荐填写：

| 提示项 | 推荐输入 |
| --- | --- |
| `username` | 你的用户名，例如 `fanyk` |
| `gvc_model_version` | 当前实验版本，例如 `v0616` |
| `dataset` | `1`、`videomme` 或直接回车 |
| `model preset` | `1` 或 `qwen3-vl-8b` |
| `gvc_ckpt_path` | 默认路径正确时直接回车 |
| `gvc_gpu_ids` | `0,1,2,3` |

### 4.3 UltraVideo

选择数据集时，在菜单里选中：

```text
ultravideo
```

然后按 Enter。文本输入模式下可以输入：

```text
2
```

或：

```text
ultravideo
```

推荐填写：

| 提示项 | 推荐输入 |
| --- | --- |
| `username` | 你的用户名，例如 `fanyk` |
| `gvc_model_version` | 当前实验版本，例如 `v0616` |
| `dataset` | `2` 或 `ultravideo` |
| `gvc_ckpt_path` | 默认路径正确时直接回车 |
| `gvc_gpu_ids` | `0,1,2,3` |

UltraVideo 不会询问 VLM 模型 preset。

UltraVideo 默认使用：

```text
UltraVideo 数据集: /workspace/s/yuanc/Datasets/UltraVideo
视频子集:          <UltraVideo 数据集>/v_1
Caption 标注:      <UltraVideo 数据集>/short.csv
```

如果 `/workspace/s/yuanc/Datasets/UltraVideo` 不存在，会尝试使用 `/yuanc/Datasets/UltraVideo`。

## 5. 输出在哪里

默认输出目录格式：

```text
outputs/<username>/<gvc-model-version>/<dataset>+<benchmark-type>/
```

常见例子：

```text
outputs/fanyk/v0616/saco_veval+gvc-segmentation/
outputs/fanyk/v0616/videomme+qwen3_vl/
outputs/fanyk/v0616/ultravideo+gvc-caption/
```

每次运行结束后优先看：

```text
benchmark_report.md
```

SACo-VEval 的关键结果文件：

```text
segmentation_eval/saco_veval_res.json
segmentation_eval/saco_veval_pred.json
```

SACo-VEval 的重建视频目录：

```text
gvc_processed_dataset/saco_reconstruction/ds_2__dsr_1__qp_42/v_1/video/
```

VideoMME 的结果通常在：

```text
combined_eval/
benchmark_report.md
```

UltraVideo 的 caption 评测结果通常在：

```text
caption_eval/original/caption_eval_results_nosample.json
caption_eval/reconstructed/caption_eval_results_nosample.json
benchmark_report.md
```

## 6. 如何判断程序跑到哪一步

SACo-VEval 主要分两步：

1. GVC reconstruction：生成 `*_recon.mp4` 重建视频。
2. SAM3 segmentation：日志里会出现 `opencv frame loading`、`propagate_in_video`。

看到 `opencv frame loading` 或 `propagate_in_video`，说明 GVC 重建视频已经生成，程序正在跑 segmentation。

VideoMME 主要分三步：

1. 扫描原视频。
2. GVC 重建视频。
3. 对原视频和重建视频分别跑 VLM 评测。

UltraVideo 主要分三步：

1. 读取 `v_1` 子集视频。
2. 使用 `run_all_combos-yc-videoufo.sh` 做 GVC 重建。
3. 使用 `eval_caption.py` 分别评测原视频和重建视频，并生成 report。

## 7. 需要额外参数的情况

交互式模式覆盖了最常用输入。如果路径或评测设置不是默认值，可以在启动 `gvc-benchmark` 时额外加少量参数。

SACo 数据集或 SAM3 模型不在默认路径：

```bash
gvc-benchmark \
  --saco-root /path/to/SACo-VEval \
  --saco-sam3-model-dir /path/to/sam3
```

SACo 的 SAM3 segmentation 希望使用多卡：

```bash
gvc-benchmark --sam3-gpu-ids 0,1,2,3
```

UltraVideo 数据集不在默认路径：

```bash
gvc-benchmark --ultravideo-root /path/to/UltraVideo
```

UltraVideo caption 模型不使用默认路径：

```bash
gvc-benchmark --caption-model-path /path/to/Qwen3-VL-8B-Instruct
```

只想快速试跑少量数据：

```bash
gvc-benchmark --limit 1
```

## 8. 常见问题

### 8.1 `FileNotFoundError: ffmpeg`

说明当前环境找不到 `ffmpeg`。先确认：

```bash
which ffmpeg
```

如果项目 `.venv/bin` 下有 ffmpeg，需要先执行：

```bash
export PATH=/public/fanyk1/gvc-bench/.venv/bin:$PATH
```

### 8.2 `fatal error: Python.h no such file or directory`

说明缺少 Python 开发头文件。Python 3.10 环境通常需要安装：

```bash
sudo apt-get install -y python3.10-dev
```

当前机器如果已经安装过，重新运行命令即可。

### 8.3 SACo 缺少 `bpe_simple_vocab_16e6.txt.gz`

确认 SAM3 资产文件存在：

```bash
ls /yuanc/Datasets/SACo-VEval/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz
```

如果报的是 `/workspace/s/yuanc/...` 路径，需要确认兼容路径或软链接是否存在：

```bash
ls /workspace/s/yuanc/Datasets/SACo-VEval
ls /workspace/s/yuanc/Models/sam3
```

### 8.4 重新运行会不会重复做 GVC 重建

通常不会。`gvc-benchmark` 会检查已有输出，已存在的重建结果会跳过。

如果更换了 `username`、`gvc_model_version` 或 GVC 参数，会写到新的输出目录，相当于重新跑一份。
