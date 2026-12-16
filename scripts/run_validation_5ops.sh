#!/bin/bash
# Five-operator validation run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KERNELS="${KERNEL_INIT_ROOT:-/data/lihl/code/kernel-cuda-init}"
OPS="$KERNELS/level1-oneshape"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-validation-5ops}"
export NUM_ITERATIONS="${NUM_ITERATIONS:-20}"
export CONCURRENCY="${CONCURRENCY:-4}"
export CANDIDATE_PROFILE="${CANDIDATE_PROFILE:-true}"
export OPERATOR_PATHS="${OPERATOR_PATHS:-$OPS/001_Square_matrix_multiplication $OPS/002_Standard_matrix_multiplication $OPS/021_Sigmoid $OPS/050_conv_standard_2D__square_input__square_kernel $OPS/089_cumsum}"
exec "$ROOT/scripts/launch_ab.sh"
