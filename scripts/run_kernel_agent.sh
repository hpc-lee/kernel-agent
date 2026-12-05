#!/bin/bash
# Runner for KernelAgent single-shape optimization.
# Compilation and GPU execution use shared HTTP services; no local server is started here.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

echo "=========================================="
echo "KernelAgent Single-Shape Optimization"
echo "=========================================="

EXPERIMENT_NAME="level1-oneshape"

# Gateway model name (sent in the API request).
export MODEL=deepseek-flash
# Output directory name under output/ (filesystem-safe; may differ from MODEL).
export OUTPUT_MODEL_NAME=deepseek-v4.1-flash

export NUM_ITERATIONS=200
# Reasoning effort: low / high / max.
export REASONING_EFFORT=max

# Target GPU hardware. Leave GPU_MODEL/GPU_FORM_FACTOR empty to auto-detect from
# the shared GPU service; GPU_SM is auto-matched from GPU_MODEL in the preflight.
# Set GPU_MODEL explicitly when the service name is disguised (e.g. an H100
# reporting itself as H800).
GPU_MODEL="${GPU_MODEL:-}"
GPU_FORM_FACTOR="${GPU_FORM_FACTOR:-}"
GPU_SM="${GPU_SM:-}"
export GPU_MODEL GPU_FORM_FACTOR GPU_SM

# Shared compile / GPU services (already running; edit these two lines for
# remote hosts). Start them separately with scripts/start_shared_services.sh.
COMPILE_SERVER_URL="http://localhost:2011"
GPU_SERVER_URL="http://localhost:2002"
export COMPILE_SERVER_URL GPU_SERVER_URL

CONCURRENCY=1

# Every operator task must be listed explicitly.
OPERATOR_PATHS=(
    "/data/lihl/code/kernel-cuda/level1-oneshape/001_Square_matrix_multiplication"
    "/data/lihl/code/kernel-cuda/level1-oneshape/002_Standard_matrix_multiplication"
)

echo "Checking shared services and resolving GPU target..."
RESOLVED="$(python scripts/check_shared_services.py \
  --compile-url "$COMPILE_SERVER_URL" \
  --gpu-url "$GPU_SERVER_URL" \
  --gpu-model "$GPU_MODEL" \
  --gpu-form-factor "$GPU_FORM_FACTOR" \
  --gpu-sm "$GPU_SM")" || exit 1
eval "$RESOLVED"
export GPU_MODEL GPU_FORM_FACTOR GPU_SM

echo "Configuration:"
echo "  Gateway model: $MODEL"
echo "  Output model dir: $OUTPUT_MODEL_NAME"
echo "  Experiment: $EXPERIMENT_NAME"
echo "  GPU: $GPU_MODEL / $GPU_FORM_FACTOR ($GPU_SM)"
echo "  Iterations: $NUM_ITERATIONS"
echo "  Compile service: $COMPILE_SERVER_URL"
echo "  GPU service: $GPU_SERVER_URL"
echo "  Concurrency: $CONCURRENCY"
echo "  Operators:"
for op in "${OPERATOR_PATHS[@]}"; do
    echo "    - $op"
done
echo ""

if [ ! -d "src" ]; then
    echo "Error: src directory not found. Please ensure this script is in the KernelAgent repository."
    exit 1
fi

echo "Testing LLM service..."
if ! python scripts/test_llm.py; then
    echo ""
    echo "=============================================================="
    echo "  ERROR: LLM service test FAILED!"
    echo "  Check .env (OPENAI_API_KEY / OPENAI_BASE_URL) and MODEL."
    echo "  Aborting."
    echo "=============================================================="
    exit 1
fi
echo "LLM service OK."
echo ""

python scripts/run_optimization.py \
  --experiment-name "$EXPERIMENT_NAME" \
  --concurrency "$CONCURRENCY" \
  "${OPERATOR_PATHS[@]}"

EXIT_CODE=$?
echo ""
echo "run_optimization.py exited with status $EXIT_CODE"
exit $EXIT_CODE
