#!/bin/bash
# One-operator, two-step smoke test for the full agent pipeline.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KERNELS="${KERNEL_INIT_ROOT:-/data/lihl/code/kernel-cuda-init}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-smoke-1op}"
export NUM_ITERATIONS="${NUM_ITERATIONS:-2}"
export CONCURRENCY="${CONCURRENCY:-1}"
export OPERATOR_PATHS="${OPERATOR_PATHS:-$KERNELS/level1-oneshape/001_Square_matrix_multiplication}"
exec "$ROOT/scripts/launch_ab.sh"
