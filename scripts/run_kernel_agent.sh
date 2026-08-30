#!/bin/bash
# Runner Script for KernelAgent
# Runs the NCU-guided kernel optimization pipeline.

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Change to root directory
cd "$ROOT_DIR"

echo "=========================================="
echo "KernelAgent Runtime Timing Analysis"
echo "=========================================="

# Configuration
EXPERIMENT_NAME="level1"
export MODEL=deepseek-v4-pro
export NUM_ITERATIONS=200
# Repair-attempt caps: initial code (aborts the run) vs per-iteration candidates.
export INIT_MAX_FIX_ATTEMPTS=10
export ITER_MAX_FIX_ATTEMPTS=10
# NCU samples for the initial code (1 full + the rest cycles-only, averaged).
export INIT_PROFILE_RUNS=5
export COMMIT_THRESHOLD=0.95
# Resume interrupted runs by default; set to false to restart from scratch.
export RESUME=false
# LLM internal reasoning (thinking) mode; set false for lower latency.
export THINKING=true
# Reasoning effort for thinking-mode calls: low / high / max (empty = default).
export REASONING_EFFORT=low
# GPUs to use (one worker per card). Comment out to use ALL GPUs on this machine.
export GPU_IDS=3
# Number of operators optimized in parallel (each needs its own GPU card).
CONCURRENCY=1
COMPILE_SERVER_PORT=2011
GPU_SERVER_PORT=2002

# Operators to optimize (repo-relative paths to problem directories)
OPERATOR_PATHS=(
    "data/kernelbench-cuda/level1/001_Square_matrix_multiplication"
)

echo "Configuration:"
echo "  Model: $MODEL"
echo "  Experiment: $EXPERIMENT_NAME"
echo "  Iterations: $NUM_ITERATIONS"
echo "  Init fix attempts: $INIT_MAX_FIX_ATTEMPTS"
echo "  Iter fix attempts: $ITER_MAX_FIX_ATTEMPTS"
echo "  Init profile runs: $INIT_PROFILE_RUNS"
echo "  Commit threshold: $COMMIT_THRESHOLD"
echo "  Resume: $RESUME"
echo "  GPU IDs: ${GPU_IDS:-all}"
echo "  Concurrency: $CONCURRENCY"
echo "  Operators:"
for op in "${OPERATOR_PATHS[@]}"; do
    echo "    - $op"
done
echo ""

# Check if we're in the right directory
if [ ! -d "src" ]; then
    echo "Error: src directory not found. Please ensure this script is in the KernelAgent repository."
    exit 1
fi

# Check if GPU is available
if ! nvidia-smi > /dev/null 2>&1; then
    echo "Warning: nvidia-smi not available. GPU operations may fail."
fi

# Test LLM service before starting any servers
echo "Testing LLM service..."
if ! python scripts/test_llm.py; then
    echo ""
    echo "=============================================================="
    echo "  ERROR: LLM service test FAILED!"
    echo "  Check .env (OPENAI_API_KEY / OPENAI_BASE_URL) and MODEL."
    echo "  Aborting before starting servers."
    echo "=============================================================="
    exit 1
fi
echo "LLM service OK."
echo ""

# Server logs go into the experiment output directory (same tree as results).
SERVER_LOG_DIR="output/$(echo "$MODEL" | tr '/' '-')/$EXPERIMENT_NAME"
mkdir -p "$SERVER_LOG_DIR"

# Server lifecycle (compile server + GPU server) is owned by this script.
# start_servers exports COMPILE_SERVER_URL / GPU_SERVER_URL and installs the
# SIGINT/SIGTERM cleanup trap.
source scripts/start_servers.sh
start_servers || exit 1

# Run NCU-guided optimization
python scripts/run_optimization.py \
  --experiment-name "$EXPERIMENT_NAME" \
  --concurrency "$CONCURRENCY" \
  "${OPERATOR_PATHS[@]}"

EXIT_CODE=$?

if [ $EXIT_CODE -ne 0 ]; then
    echo "run_optimization.py exited with status $EXIT_CODE (non-fatal)."
fi

# Cleanup: stop the servers
echo ""
echo "Cleaning up servers..."
stop_servers

# Exit with appropriate code
if [ $EXIT_CODE -eq 0 ]; then
    exit 0
else
    exit 1
fi
