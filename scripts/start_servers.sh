#!/bin/bash
# Server lifecycle management for the optimization pipeline.
#
# This file is meant to be SOURCED (not executed) from run_kernel_agent.sh:
#   source scripts/start_servers.sh
#   start_servers || exit 1
#   ... run the optimization ...
#   stop_servers
#
# It owns the compile server (port 2011) and the GPU server (port 2002),
# exports their URLs (COMPILE_SERVER_URL / GPU_SERVER_URL), and cleans both
# up on normal exit and on SIGINT/SIGTERM.

# Ports are configured in run_kernel_agent.sh (COMPILE_SERVER_PORT / GPU_SERVER_PORT).
COMPILE_SERVER_PID=""
GPU_SERVER_PID=""


start_servers() {
    COMPILE_SERVER_URL="http://localhost:${COMPILE_SERVER_PORT:-2011}"
    GPU_SERVER_URL="http://localhost:${GPU_SERVER_PORT:-2002}"

    # ---------------------------------------------------------------
    # Start the compile server
    # ---------------------------------------------------------------
    # SERVER_LOG_DIR is created and exported by run_kernel_agent.sh.
    echo "Starting compile server (log: $SERVER_LOG_DIR/compile_server.log)..."
    python -m src.servers.compile --port "$COMPILE_SERVER_PORT" --num-workers 8 --artifacts-dir /tmp/kernel_agent > "$SERVER_LOG_DIR/compile_server.log" 2>&1 &
    COMPILE_SERVER_PID=$!
    sleep 5

    if ! kill -0 $COMPILE_SERVER_PID 2>/dev/null; then
        echo "Error: Failed to start compile server (see out/compile_server.log)"
        return 1
    fi
    echo "Compile server started at: $COMPILE_SERVER_URL (PID: $COMPILE_SERVER_PID)"

    # ---------------------------------------------------------------
    # Start the GPU server
    # ---------------------------------------------------------------
    echo "Starting GPU server (log: $SERVER_LOG_DIR/gpu_server.log)..."
    python -m src.servers.gpu --port "$GPU_SERVER_PORT" > "$SERVER_LOG_DIR/gpu_server.log" 2>&1 &
    GPU_SERVER_PID=$!
    sleep 5

    if ! kill -0 $GPU_SERVER_PID 2>/dev/null; then
        echo "Error: Failed to start GPU server (see out/gpu_server.log)"
        return 1
    fi
    echo "GPU server started at: $GPU_SERVER_URL (PID: $GPU_SERVER_PID)"

    # ---------------------------------------------------------------
    # Export server URLs for run_optimization.py
    # ---------------------------------------------------------------
    export COMPILE_SERVER_URL="$COMPILE_SERVER_URL"
    export GPU_SERVER_URL="$GPU_SERVER_URL"
    echo "Exported COMPILE_SERVER_URL=$COMPILE_SERVER_URL and GPU_SERVER_URL=$GPU_SERVER_URL"
}


stop_servers() {
    echo "Cleaning up processes..."

    # Kill compile server
    if [ -n "$COMPILE_SERVER_PID" ] && kill -0 $COMPILE_SERVER_PID 2>/dev/null; then
        echo "Terminating compile server (PID $COMPILE_SERVER_PID)..."
        kill -TERM $COMPILE_SERVER_PID 2>/dev/null
        sleep 1
        if kill -0 $COMPILE_SERVER_PID 2>/dev/null; then
            kill -KILL $COMPILE_SERVER_PID 2>/dev/null
        fi
    fi

    # Backup cleanup for compiler servers by port
    if command -v lsof >/dev/null 2>&1; then
        for port in "${COMPILE_SERVER_PORT:-2011}"; do
            COMPILER_PID=$(lsof -ti:$port 2>/dev/null)
            if [ -n "$COMPILER_PID" ]; then
                echo "Terminating compiler server on port $port (PID $COMPILER_PID)..."
                kill -TERM $COMPILER_PID 2>/dev/null
                sleep 1
                if kill -0 $COMPILER_PID 2>/dev/null; then
                    kill -KILL $COMPILER_PID 2>/dev/null
                fi
            fi
        done
    else
        # Kill any python processes with compile server keywords
        pkill -f "src.servers.compile" 2>/dev/null || true
    fi

    # Kill GPU server
    if [ -n "$GPU_SERVER_PID" ] && kill -0 $GPU_SERVER_PID 2>/dev/null; then
        echo "Terminating GPU server (PID $GPU_SERVER_PID)..."
        kill -TERM $GPU_SERVER_PID 2>/dev/null
        sleep 1
        if kill -0 $GPU_SERVER_PID 2>/dev/null; then
            kill -KILL $GPU_SERVER_PID 2>/dev/null
        fi
    fi
}


cleanup_all() {
    echo ""
    echo "=========================================="
    echo "Interrupt received! Cleaning up..."
    echo "=========================================="

    stop_servers

    echo "Cleanup completed. Exiting..."
    exit 130  # Standard exit code for Ctrl+C
}

# Set up signal trap for SIGINT (Ctrl+C) and SIGTERM
trap cleanup_all SIGINT SIGTERM
