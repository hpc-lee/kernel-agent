#!/bin/bash
# Deep-exploration gate off: reference-parity stop is false.
set -euo pipefail
export STOP_AT_REFERENCE_PARITY="false"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-deepE-gate-off-8ops}"
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/run_ab_8ops.sh"
