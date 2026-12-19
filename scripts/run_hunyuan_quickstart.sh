#!/usr/bin/env bash
# Quickstart: plug-and-play SVD-Cache on HuggingFace Diffusers HunyuanVideo.
#
# Example:
#   PREDICTOR=foca INTERVAL=5 NUM_FRAMES=65 bash scripts/run_hunyuan_quickstart.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-hunyuanvideo-community/HunyuanVideo}"
PROMPT="${PROMPT:-A cat walks on the grass, realistic cinematic video.}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-640}"
NUM_FRAMES="${NUM_FRAMES:-65}"
NUM_STEPS="${NUM_STEPS:-50}"

TAU="${TAU:-0.85}"
PREDICTOR="${PREDICTOR:-foca}"
INTERVAL="${INTERVAL:-5}"

# Automatically use the bundled precomputed HunyuanVideo basis if present (set LOAD_BASIS="" to fit online)
DEFAULT_BASIS="${REPO_ROOT}/bases/hunyuan_video_basis.pt"
if [[ "${LOAD_BASIS+set}" != "set" && -f "${DEFAULT_BASIS}" ]]; then
    LOAD_BASIS="${DEFAULT_BASIS}"
fi

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs}"
mkdir -p "${OUT_DIR}"
OUTPUT="${OUTPUT:-${OUT_DIR}/hunyuan_${PREDICTOR}_N${INTERVAL}.mp4}"

EXTRA_ARGS=()
if [[ -n "${LOAD_BASIS:-}" ]]; then
    EXTRA_ARGS+=(--load_basis "${LOAD_BASIS}")
fi
if [[ -n "${SAVE_BASIS:-}" ]]; then
    EXTRA_ARGS+=(--save_basis "${SAVE_BASIS}")
fi

"${PYTHON}" "${REPO_ROOT}/scripts/examples/quickstart_hunyuan_diffusers.py" \
    --model "${MODEL}" \
    --prompt "${PROMPT}" \
    --height "${HEIGHT}" \
    --width "${WIDTH}" \
    --num_frames "${NUM_FRAMES}" \
    --num_steps "${NUM_STEPS}" \
    --energy_threshold "${TAU}" \
    --principal_predictor "${PREDICTOR}" \
    --interval "${INTERVAL}" \
    --output "${OUTPUT}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
