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

# Target GPU hardware: model selects knowledge_base/gpu/<model>.md,
# GPU_SM is the nvcc architecture flag.
export GPU_MODEL=a40
export GPU_SM=sm_86
export GPU_FORM_FACTOR=pcie

# Shared compile / GPU services (already running; may be remote).
# Start them separately with scripts/start_shared_services.sh.
export COMPILE_SERVER_URL="${COMPILE_SERVER_URL:-http://localhost:2011}"
export GPU_SERVER_URL="${GPU_SERVER_URL:-http://localhost:2002}"

CONCURRENCY=1

# Every operator task must be listed explicitly.
OPERATOR_PATHS=(
    "/data/lihl/code/kernel-cuda/level1-oneshape/001_Square_matrix_multiplication"
    "/data/lihl/code/kernel-cuda/level1-oneshape/002_Standard_matrix_multiplication"
)

echo "Configuration:"
echo "  Gateway model: $MODEL"
echo "  Output model dir: $OUTPUT_MODEL_NAME"
echo "  Experiment: $EXPERIMENT_NAME"
echo "  GPU: $GPU_MODEL ($GPU_SM)"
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
