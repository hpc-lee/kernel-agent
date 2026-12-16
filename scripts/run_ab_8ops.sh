#!/bin/bash
# Eight-operator A/B run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KERNELS="${KERNEL_INIT_ROOT:-/data/lihl/code/kernel-cuda-init}"
OPS="$KERNELS/level1-oneshape"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-ab-8ops}"
export NUM_ITERATIONS="${NUM_ITERATIONS:-20}"
export CONCURRENCY="${CONCURRENCY:-4}"
export CANDIDATE_PROFILE="${CANDIDATE_PROFILE:-true}"
export OPERATOR_PATHS="${OPERATOR_PATHS:-$OPS/001_Square_matrix_multiplication $OPS/002_Standard_matrix_multiplication $OPS/003_Batched_matrix_multiplication $OPS/006_Matmul_with_large_K_dimension $OPS/007_Matmul_with_small_K_dimension $OPS/008_Matmul_with_irregular_shapes $OPS/021_Sigmoid $OPS/089_cumsum}"
exec "$ROOT/scripts/launch_ab.sh"
