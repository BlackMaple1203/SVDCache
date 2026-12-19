#!/usr/bin/env bash
# Quickstart: plug-and-play SVD-Cache on HuggingFace Diffusers FLUX.1-dev.
#
# Override any setting via environment variables, e.g.:
#   PREDICTOR=hicache INTERVAL=5 TAU=0.85 bash scripts/run_flux_quickstart.sh
#   SCHEDULER=teacache REL_L1_THRESH=0.4 bash scripts/run_flux_quickstart.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-black-forest-labs/FLUX.1-dev}"
PROMPT="${PROMPT:-A red colored car parked on a rainy neon street.}"
NUM_STEPS="${NUM_STEPS:-50}"
GUIDANCE="${GUIDANCE:-3.5}"
HEIGHT="${HEIGHT:-1024}"
WIDTH="${WIDTH:-1024}"
SEED="${SEED:-0}"

TAU="${TAU:-0.85}"
PREDICTOR="${PREDICTOR:-foca}"         # foca | ema | hicache | taylor | ab | lagrange | speca | delta | reuse
RESIDUAL="${RESIDUAL:-reuse}"          # reuse | ema | discard | ...
SCHEDULER="${SCHEDULER:-uniform}"      # uniform | teacache | magcache | custom
INTERVAL="${INTERVAL:-5}"
FIRST_ENHANCE="${FIRST_ENHANCE:-3}"
REL_L1_THRESH="${REL_L1_THRESH:-0.4}"

# Automatically use the bundled precomputed FLUX basis if present (set LOAD_BASIS="" to fit online)
DEFAULT_BASIS="${REPO_ROOT}/bases/flux1_dev_basis.pt"
if [[ "${MODEL,,}" == *"schnell"* && -f "${REPO_ROOT}/bases/flux1_schnell_basis.pt" ]]; then
    DEFAULT_BASIS="${REPO_ROOT}/bases/flux1_schnell_basis.pt"
fi
if [[ "${LOAD_BASIS+set}" != "set" && -f "${DEFAULT_BASIS}" ]]; then
    LOAD_BASIS="${DEFAULT_BASIS}"
fi

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs}"
mkdir -p "${OUT_DIR}"
OUTPUT="${OUTPUT:-${OUT_DIR}/flux_${PREDICTOR}_N${INTERVAL}.png}"

EXTRA_ARGS=()
if [[ -n "${LOAD_BASIS:-}" ]]; then
    EXTRA_ARGS+=(--load_basis "${LOAD_BASIS}")
fi
if [[ -n "${SAVE_BASIS:-}" ]]; then
    EXTRA_ARGS+=(--save_basis "${SAVE_BASIS}")
fi

"${PYTHON}" "${REPO_ROOT}/scripts/examples/quickstart_flux_diffusers.py" \
    --model "${MODEL}" \
    --prompt "${PROMPT}" \
    --num_steps "${NUM_STEPS}" \
    --guidance "${GUIDANCE}" \
    --height "${HEIGHT}" \
    --width "${WIDTH}" \
    --seed "${SEED}" \
    --mode energy \
    --energy_threshold "${TAU}" \
    --principal_predictor "${PREDICTOR}" \
    --residual_predictor "${RESIDUAL}" \
    --scheduler "${SCHEDULER}" \
    --interval "${INTERVAL}" \
    --first_enhance "${FIRST_ENHANCE}" \
    --rel_l1_thresh "${REL_L1_THRESH}" \
    --output "${OUTPUT}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
