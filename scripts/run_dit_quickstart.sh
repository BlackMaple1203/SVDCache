#!/usr/bin/env bash
# Quickstart: plug-and-play SVD-Cache on Diffusers DiT-XL/2-256 using the precomputed SVD basis.
#
# Example:
#   CLASS_LABEL=207 PREDICTOR=foca INTERVAL=4 bash scripts/run_dit_quickstart.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-facebook/DiT-XL-2-256}"
CLASS_LABEL="${CLASS_LABEL:-207}"      # 207 = golden retriever
NUM_STEPS="${NUM_STEPS:-25}"
SEED="${SEED:-0}"

TAU="${TAU:-0.85}"
PREDICTOR="${PREDICTOR:-foca}"
RESIDUAL="${RESIDUAL:-reuse}"
INTERVAL="${INTERVAL:-4}"
FIRST_ENHANCE="${FIRST_ENHANCE:-2}"

# Automatically use the bundled precomputed basis if present (set LOAD_BASIS="" to fit online)
DEFAULT_BASIS="${REPO_ROOT}/bases/dit_xl_2_256_basis.pt"
if [[ "${LOAD_BASIS+set}" != "set" && -f "${DEFAULT_BASIS}" ]]; then
    LOAD_BASIS="${DEFAULT_BASIS}"
fi

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs}"
mkdir -p "${OUT_DIR}"
OUTPUT="${OUTPUT:-${OUT_DIR}/dit_cls${CLASS_LABEL}_${PREDICTOR}_N${INTERVAL}.png}"

EXTRA_ARGS=()
if [[ -n "${LOAD_BASIS:-}" ]]; then
    EXTRA_ARGS+=(--load_basis "${LOAD_BASIS}")
fi
if [[ -n "${SAVE_BASIS:-}" ]]; then
    EXTRA_ARGS+=(--save_basis "${SAVE_BASIS}")
fi

"${PYTHON}" "${REPO_ROOT}/scripts/examples/quickstart_dit_diffusers.py" \
    --model "${MODEL}" \
    --class_label "${CLASS_LABEL}" \
    --num_steps "${NUM_STEPS}" \
    --seed "${SEED}" \
    --energy_threshold "${TAU}" \
    --principal_predictor "${PREDICTOR}" \
    --residual_predictor "${RESIDUAL}" \
    --interval "${INTERVAL}" \
    --first_enhance "${FIRST_ENHANCE}" \
    --output "${OUTPUT}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
