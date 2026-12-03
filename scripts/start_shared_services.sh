#!/bin/bash
# Start the shared compile and GPU services (server side).
# Run this on the machine that provides the services. Clients only need the
# service URLs (COMPILE_SERVER_URL / GPU_SERVER_URL).
#
# Overridable environment:
#   COMPILE_SERVER_HOST (default 0.0.0.0)  COMPILE_SERVER_PORT (default 2011)
#   GPU_SERVER_HOST     (default 0.0.0.0)  GPU_SERVER_PORT     (default 2002)
#   COMPILE_SERVER_WORKERS (default 8)     ARTIFACTS_DIR       (default /tmp/kernel_agent)
#   GPU_IDS (optional, comma separated; empty = all GPUs)
#   LOG_DIR (default /tmp/kernel_agent_logs)

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

COMPILE_HOST="${COMPILE_SERVER_HOST:-0.0.0.0}"
COMPILE_PORT="${COMPILE_SERVER_PORT:-2011}"
COMPILE_WORKERS="${COMPILE_SERVER_WORKERS:-8}"
GPU_HOST="${GPU_SERVER_HOST:-0.0.0.0}"
GPU_PORT="${GPU_SERVER_PORT:-2002}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-/tmp/kernel_agent}"
LOG_DIR="${LOG_DIR:-/tmp/kernel_agent_logs}"

mkdir -p "$ARTIFACTS_DIR" "$LOG_DIR"

export GPU_IDS="${GPU_IDS:-}"

nohup python3 -m src.servers.compile \
  --host "$COMPILE_HOST" \
  --port "$COMPILE_PORT" \
  --num-workers "$COMPILE_WORKERS" \
  --artifacts-dir "$ARTIFACTS_DIR" \
  > "$LOG_DIR/compile_server.log" 2>&1 &
COMPILE_PID=$!

nohup python3 -m src.servers.gpu \
  --host "$GPU_HOST" \
  --port "$GPU_PORT" \
  > "$LOG_DIR/gpu_server.log" 2>&1 &
GPU_PID=$!

echo "$COMPILE_PID" > "$LOG_DIR/compile_server.pid"
echo "$GPU_PID" > "$LOG_DIR/gpu_server.pid"

wait_for() {
  local url="$1"
  local name="$2"
  for _ in $(seq 1 60); do
    if curl -sf --max-time 2 "$url/health" > /dev/null; then
      echo "$name healthy at $url"
      return 0
    fi
    sleep 1
  done
  echo "$name failed to become healthy at $url (see $LOG_DIR)" >&2
  return 1
}

wait_for "http://127.0.0.1:${COMPILE_PORT}" "compile server"
wait_for "http://127.0.0.1:${GPU_PORT}" "gpu server"

echo "Reachable service URLs (use these on other machines):"
for ip in $(ip -4 -o addr show scope global 2>/dev/null | awk '$2 !~ /^(docker|br-|veth)/ {print $4}' | cut -d/ -f1); do
  echo "  COMPILE_SERVER_URL=http://${ip}:${COMPILE_PORT}"
  echo "  GPU_SERVER_URL=http://${ip}:${GPU_PORT}"
done

echo "PIDs: compile=$COMPILE_PID gpu=$GPU_PID"
echo "Logs: $LOG_DIR"
