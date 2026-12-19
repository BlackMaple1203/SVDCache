#!/usr/bin/env bash
# Quickstart: Multi-band heterogeneous rank routing on Diffusers FLUX.1-dev
#   ranks [0, 16)  -> HiCache (Scaled-Hermite)
#   ranks [16, 40) -> FoCa (BDF-2 + Heun)
#   ranks [40, 64) -> EMA
#   residual       -> Direct Reuse
#
# Example:
#   SCHEDULER=teacache REL_L1_THRESH=0.4 bash scripts/run_flux_multiband.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-black-forest-labs/FLUX.1-dev}"
PROMPT="${PROMPT:-A golden retriever sitting in a sunlit garden, cinematic photography.}"
NUM_STEPS="${NUM_STEPS:-50}"
INTERVAL="${INTERVAL:-5}"
FIRST_ENHANCE="${FIRST_ENHANCE:-3}"
SCHEDULER="${SCHEDULER:-uniform}"      # uniform | teacache | magcache
REL_L1_THRESH="${REL_L1_THRESH:-0.4}"
SEED="${SEED:-0}"

# Automatically use the bundled precomputed FLUX basis if present (set LOAD_BASIS="" to fit online)
DEFAULT_BASIS="${REPO_ROOT}/bases/flux1_dev_basis.pt"
if [[ "${LOAD_BASIS+set}" != "set" && -f "${DEFAULT_BASIS}" ]]; then
    LOAD_BASIS="${DEFAULT_BASIS}"
fi

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs}"
mkdir -p "${OUT_DIR}"
OUTPUT="${OUTPUT:-${OUT_DIR}/flux_multiband_${SCHEDULER}_N${INTERVAL}.png}"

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
    --seed "${SEED}" \
    --mode multiband \
    --residual_predictor reuse \
    --scheduler "${SCHEDULER}" \
    --interval "${INTERVAL}" \
    --first_enhance "${FIRST_ENHANCE}" \
    --rel_l1_thresh "${REL_L1_THRESH}" \
    --output "${OUTPUT}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
