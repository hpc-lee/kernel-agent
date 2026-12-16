#!/bin/bash
# Arm C: continuation + commit audit + shortlist + near-gate + stop.
set -euo pipefail
export PHASE_REASONING_EFFORT_PURPOSES="${PHASE_REASONING_EFFORT_PURPOSES:-technique}"
export DIAGNOSIS_SHORTLIST="${DIAGNOSIS_SHORTLIST:-true}"
export NEAR_GATE_REMEASURE="${NEAR_GATE_REMEASURE:-true}"
export STOP_AT_REFERENCE_PARITY="${STOP_AT_REFERENCE_PARITY:-true}"
export MAX_CONTINUATION_STEPS="${MAX_CONTINUATION_STEPS:-2}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-arm-c-8ops}"
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/run_ab_8ops.sh"
