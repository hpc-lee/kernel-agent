#!/bin/bash
# Deep-exploration gate on: reference-parity stop is true.
set -euo pipefail
export STOP_AT_REFERENCE_PARITY="true"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-deepE-gate-on-8ops}"
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/run_ab_8ops.sh"
