#!/bin/bash
# Generic launcher for an A/B or validation experiment.
#
# Required environment:
#   EXPERIMENT_NAME   experiment directory name under output/<model>/
#   OPERATOR_PATHS    whitespace-separated operator directories
# Optional:
#   NUM_ITERATIONS    default 20
#   CONCURRENCY       default 4
#   OUTPUT_MODEL_NAME default deepseek-v4.1-flash
# Any other KNOWN_* / feature environment variables are inherited unchanged.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

: "${EXPERIMENT_NAME:?set EXPERIMENT_NAME}"
: "${OPERATOR_PATHS:?set OPERATOR_PATHS}"
export NUM_ITERATIONS="${NUM_ITERATIONS:-20}"
CONCURRENCY="${CONCURRENCY:-4}"
export OUTPUT_MODEL_NAME="${OUTPUT_MODEL_NAME:-deepseek-v4.1-flash}"
export MODEL="${MODEL:-deepseek-flash}"
export COMPILE_SERVER_URL="${COMPILE_SERVER_URL:-http://localhost:2011}"
export GPU_SERVER_URL="${GPU_SERVER_URL:-http://localhost:2002}"

RESOLVED="$(python scripts/check_shared_services.py \
  --compile-url "$COMPILE_SERVER_URL" \
  --gpu-url "$GPU_SERVER_URL" \
  --gpu-model "${GPU_MODEL:-}" 2>/dev/null)"
eval "$RESOLVED"
export GPU_MODEL GPU_FORM_FACTOR GPU_SM

# shellcheck disable=SC2086
python scripts/run_optimization.py \
  --experiment-name "$EXPERIMENT_NAME" \
  --concurrency "$CONCURRENCY" \
  $OPERATOR_PATHS
