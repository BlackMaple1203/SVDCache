#!/usr/bin/env bash
# Two-stage workflow:
#   1. Fit and save a portable offline SVD basis (.pt) once from a reference prompt.
#   2. Reuse the saved basis on new prompts without refitting SVD.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-black-forest-labs/FLUX.1-dev}"
PREDICTOR="${PREDICTOR:-foca}"
TAU="${TAU:-0.85}"
INTERVAL="${INTERVAL:-5}"
NUM_STEPS="${NUM_STEPS:-50}"

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs}"
BASIS_PATH="${BASIS_PATH:-${OUT_DIR}/flux_basis_tau${TAU}.pt}"
mkdir -p "${OUT_DIR}"

echo "=== [Stage 1/2] Fitting & saving one-time offline SVD basis to ${BASIS_PATH} ==="
"${PYTHON}" "${REPO_ROOT}/scripts/examples/quickstart_flux_diffusers.py" \
    --model "${MODEL}" \
    --prompt "A red colored car parked on a rainy neon street." \
    --num_steps "${NUM_STEPS}" \
    --energy_threshold "${TAU}" \
    --principal_predictor "${PREDICTOR}" \
    --interval "${INTERVAL}" \
    --save_basis "${BASIS_PATH}" \
    --output "${OUT_DIR}/flux_stage1_fit.png"

echo ""
echo "=== [Stage 2/2] Cross-prompt reuse with preloaded basis (zero SVD overhead) ==="
"${PYTHON}" "${REPO_ROOT}/scripts/examples/quickstart_flux_diffusers.py" \
    --model "${MODEL}" \
    --prompt "An astronaut riding a horse on Mars, ultra detailed, 8k." \
    --num_steps "${NUM_STEPS}" \
    --energy_threshold "${TAU}" \
    --principal_predictor "${PREDICTOR}" \
    --interval "${INTERVAL}" \
    --load_basis "${BASIS_PATH}" \
    --output "${OUT_DIR}/flux_stage2_reuse.png"
