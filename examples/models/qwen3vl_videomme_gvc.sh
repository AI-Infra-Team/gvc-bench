#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

PYTHON="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
GVC_BENCHMARK="${GVC_BENCHMARK:-${REPO_ROOT}/.venv/bin/gvc-benchmark}"

TASKS="${TASKS:-videomme}"
MODEL_BACKEND="${MODEL_BACKEND:-qwen3_vl}"
MODEL="${MODEL:-/ddn/gemini/gemini-sharedata/space/dx9ywsmxu6ql/Models/Qwen3-VL-8B-Instruct}"
LIMIT="${LIMIT:-8}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-12346}"
BENCHMARK_USERNAME="${BENCHMARK_USERNAME:-${USERNAME:-}}"
GVC_MODEL_VERSION="${GVC_MODEL_VERSION:-}"

GVC_CKPT_PATH="${GVC_CKPT_PATH:-${REPO_ROOT}/GVC/checkpoints/distilled_f29_bfcanny.pt}"
GVC_GPU_IDS="${GVC_GPU_IDS:-0,1,2,3,4,5,6,7}"
GVC_ENABLE_KEY_FRAME="${GVC_ENABLE_KEY_FRAME:-0}"

export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"

if [[ ! -x "${PYTHON}" ]]; then
    echo "Python executable does not exist or is not executable: ${PYTHON}" >&2
    exit 1
fi

if [[ ! -x "${GVC_BENCHMARK}" ]]; then
    echo "gvc-benchmark executable does not exist or is not executable: ${GVC_BENCHMARK}" >&2
    echo "Install the package in editable mode or run via: ${PYTHON} -m lmms_eval.cli.gvc_benchmark_cmd" >&2
    exit 1
fi

if [[ "${MODEL}" = /* && ! -d "${MODEL}" ]]; then
    echo "Model directory does not exist: ${MODEL}" >&2
    exit 1
fi

if [[ -z "${BENCHMARK_USERNAME}" ]]; then
    echo "BENCHMARK_USERNAME is required for organizing output directories." >&2
    exit 1
fi

if [[ ! -f "${GVC_CKPT_PATH}" ]]; then
    echo "GVC checkpoint does not exist: ${GVC_CKPT_PATH}" >&2
    exit 1
fi

args=(
    --username "${BENCHMARK_USERNAME}"
    --dataset "${TASKS}"
    --model "${MODEL_BACKEND}"
    --pretrained "${MODEL}"
    --gvc-ckpt-path "${GVC_CKPT_PATH}"
    --gvc-gpu-ids "${GVC_GPU_IDS}"
    --hf-home "${HF_HOME}"
    --eval-port "${MAIN_PROCESS_PORT}"
    --python "${PYTHON}"
    --force-qwenvl-video-reader "${FORCE_QWENVL_VIDEO_READER}"
)

if [[ -n "${GVC_MODEL_VERSION}" ]]; then
    args+=(--gvc-model-version "${GVC_MODEL_VERSION}")
fi

if [[ -n "${LIMIT}" ]]; then
    args+=(--limit "${LIMIT}")
fi

if [[ "${GVC_ENABLE_KEY_FRAME}" == "1" ]]; then
    args+=(--gvc-enable-key-frame)
fi

"${GVC_BENCHMARK}" "${args[@]}"
