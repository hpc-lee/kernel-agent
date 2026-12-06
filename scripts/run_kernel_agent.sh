#!/bin/bash
# Runner for KernelAgent single-shape optimization.
# Compilation and GPU execution use shared HTTP services; no local server is started here.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

echo "=========================================="
echo "KernelAgent Single-Shape Optimization"
echo "=========================================="

# Default regression name. Override it for a new round, e.g.
#   EXPERIMENT_NAME=round1-4ops ./scripts/run_kernel_agent.sh
# The runner refuses to replace an existing experiment unless --overwrite is
# passed to run_optimization.py.
EXPERIMENT_NAME="${EXPERIMENT_NAME:-fixed-4ops}"

# Gateway model name (sent in the API request).
export MODEL=deepseek-flash
# Output directory name under output/ (filesystem-safe; may differ from MODEL).
export OUTPUT_MODEL_NAME=deepseek-v4.1-flash

export NUM_ITERATIONS=30
# Reasoning effort: low / high / max.
export REASONING_EFFORT=max

# GPU model, SXM/PCIe form factor, and GPU_SM are auto-detected by the preflight
# from the shared GPU service. Normally no GPU variables are needed.
# Optional rare override: if the service reports a disguised model name (for
# example, an H100 reported as H800), export GPU_MODEL before running this
# script. Form factor and GPU_SM are still auto-detected; do not set them here.

# Shared compile / GPU services (already running; edit these two lines for
# remote hosts). Start them separately with scripts/start_shared_services.sh.
COMPILE_SERVER_URL="http://localhost:2011"
GPU_SERVER_URL="http://localhost:2002"
export COMPILE_SERVER_URL GPU_SERVER_URL

# Shared GPU service: each worker is pinned to a card, but jobs are taken from
# one queue and are NOT bound to a particular card. A given operator's V0,
# candidate and re-measurement can therefore land on different cards, and
# other jobs may share the card. CONCURRENCY=4 matches the worker count so the
# regression keeps all four cards busy; the card actually used is recorded per
# measurement (device field) for post-hoc comparison.
CONCURRENCY=4

# Fixed regression set: every run uses exactly these four operators.
# Do not add or remove entries here unless the regression protocol changes.
OPERATOR_PATHS=(
    "/data/lihl/code/kernel-cuda-init/level1-oneshape/003_Batched_matrix_multiplication"
    "/data/lihl/code/kernel-cuda-init/level1-oneshape/021_Sigmoid"
    "/data/lihl/code/kernel-cuda-init/level1-oneshape/050_conv_standard_2D__square_input__square_kernel"
    "/data/lihl/code/kernel-cuda-init/level1-oneshape/089_cumsum"
)

echo "Checking shared services and resolving GPU target..."
RESOLVED="$(python scripts/check_shared_services.py \
  --compile-url "$COMPILE_SERVER_URL" \
  --gpu-url "$GPU_SERVER_URL" \
  --gpu-model "${GPU_MODEL:-}")" || exit 1
eval "$RESOLVED"
export GPU_MODEL GPU_FORM_FACTOR GPU_SM

echo "Configuration:"
echo "  Gateway model: $MODEL"
echo "  Output model dir: $OUTPUT_MODEL_NAME"
echo "  Experiment: $EXPERIMENT_NAME"
echo "  GPU: $GPU_MODEL / $GPU_FORM_FACTOR ($GPU_SM)"
echo "  Max steps: $NUM_ITERATIONS"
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
