#!/usr/bin/env bash
# Zero-download quickstart: verify custom subspace routing, @register_predictor,
# generic nn.Module attachment, and benchmark all 10 built-in predictors (CPU/GPU).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python}"

echo "=== [1/2] Custom Subspace + Custom Predictor + Generic nn.Module Demo ==="
"${PYTHON}" "${REPO_ROOT}/scripts/examples/custom_subspace_and_predictor.py"

echo ""
echo "=== [2/2] Toy Trajectory Benchmark (Full-Space vs. SVD-Cache 10 Predictors) ==="
"${PYTHON}" "${REPO_ROOT}/scripts/examples/compare_predictors_toy.py"
