#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
MODEL="${MODEL:-/ddn/gemini/gemini-sharedata/space/dx9ywsmxu6ql/Models/Qwen3-VL-8B-Instruct}"

export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
# qwen-vl-utils prefers torchcodec when installed. In this environment
# torchcodec is present but cannot load FFmpeg shared libraries, which emits
# noisy "No such file or directory" OSErrors before falling back. Use decord
# by default, while allowing callers to override the backend.
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"
# pip3 install transformers==4.57.1 (Qwen3VL models)
# pip3 install ".[qwen]" (for Qwen's dependencies)

# Exmaple with Qwen3-VL-4B-Instruct: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct 
# mmmu_val,mmbench_en_dev,ocrbench,realworldqa,mmstar
if [[ "${MODEL}" = /* && ! -d "${MODEL}" ]]; then
    echo "Model directory does not exist: ${MODEL}" >&2
    exit 1
fi

"${PYTHON}" -m accelerate.commands.launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model qwen3_vl \
    --model_args="pretrained=${MODEL},max_pixels=12845056,interleave_visuals=False" \
    --tasks "videomme" \
    --batch_size 1 
    # --limit 8
