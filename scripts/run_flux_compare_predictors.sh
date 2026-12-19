#!/usr/bin/env bash
# Compare multiple built-in subspace predictors on FLUX.1-dev sharing one SVD basis.
#
# Example:
#   PREDICTORS="foca ema hicache taylor ab" INTERVAL=5 bash scripts/run_flux_compare_predictors.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-black-forest-labs/FLUX.1-dev}"
PROMPT="${PROMPT:-A red colored car parked on a rainy neon street.}"
PREDICTORS="${PREDICTORS:-foca ema hicache taylor ab reuse}"
TAU="${TAU:-0.85}"
INTERVAL="${INTERVAL:-5}"
NUM_STEPS="${NUM_STEPS:-50}"
SEED="${SEED:-0}"

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/compare_predictors}"
DEFAULT_BASIS="${REPO_ROOT}/bases/flux1_dev_basis.pt"
if [[ -f "${DEFAULT_BASIS}" ]]; then
    BASIS_PATH="${BASIS_PATH:-${DEFAULT_BASIS}}"
else
    BASIS_PATH="${BASIS_PATH:-${OUT_DIR}/shared_flux_basis.pt}"
fi
mkdir -p "${OUT_DIR}"

for pred in ${PREDICTORS}; do
    echo ""
    echo "=== Running SVD-Cache on FLUX with predictor=${pred} (tau=${TAU}, N=${INTERVAL}) ==="
    BASIS_ARGS=()
    if [[ -f "${BASIS_PATH}" ]]; then
        BASIS_ARGS=(--load_basis "${BASIS_PATH}")
    else
        BASIS_ARGS=(--save_basis "${BASIS_PATH}")
    fi

    "${PYTHON}" "${REPO_ROOT}/scripts/examples/quickstart_flux_diffusers.py" \
        --model "${MODEL}" \
        --prompt "${PROMPT}" \
        --num_steps "${NUM_STEPS}" \
        --seed "${SEED}" \
        --energy_threshold "${TAU}" \
        --principal_predictor "${pred}" \
        --residual_predictor reuse \
        --interval "${INTERVAL}" \
        --output "${OUT_DIR}/flux_${pred}_N${INTERVAL}.png" \
        "${BASIS_ARGS[@]}"
done

echo ""
echo "All outputs saved under: ${OUT_DIR}"
