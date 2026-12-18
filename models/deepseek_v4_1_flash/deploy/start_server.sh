#!/usr/bin/env bash
# Start the DeepSeek-V4.1-Flash 4-chip AX8860 Strict-AOT OpenAI-compatible server.
#
# Usage:
#   bash start_server.sh [--mock-engine] [--foreground] [-h|--help]
#
# Environment variables:
#   DSV41_PYTHON            Python interpreter (default: python3)
#   DSV41_HOST              HTTP bind host (default: 0.0.0.0)
#   DSV41_PORT              HTTP bind port (default: 8000)
#   DSV41_CHECKPOINT        Read-only checkpoint directory
#   DSV41_CACHE_DIR         AOT .compiled.axmodel cache directory
#   DSV41_AOT_MANIFEST      AOT manifest JSON path
#   DSV41_CPP_SO            Path to libdsv41_cpp_exec.so
#   DSV41_TMP_DIR           Temp/barrier directory (default: /tmp/dsv41_deploy)
#   DSV41_PID_FILE          PID file path (default: <TMP_DIR>/dsv41_server.pid)
#   DSV41_LOG_FILE          Log file path (default: <TMP_DIR>/dsv41_server.log)
#   DSV41_SKIP_PREFLIGHT    Set to 1 to bypass preflight_check.sh (default: 0)
#   DSV41_READY_TIMEOUT_S   Seconds to wait for /health ready=true (default: 300)

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

MOCK_MODE=0
FOREGROUND=0
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --mock-engine)
            MOCK_MODE=1
            EXTRA_ARGS+=("--mock-engine")
            shift
            ;;
        --foreground)
            FOREGROUND=1
            shift
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

PYTHON_BIN="${DSV41_PYTHON:-python3}"
HOST="${DSV41_HOST:-0.0.0.0}"
PORT="${DSV41_PORT:-8000}"
TMP_DIR="${DSV41_TMP_DIR:-/tmp/dsv41_deploy}"
PID_FILE="${DSV41_PID_FILE:-$TMP_DIR/dsv41_server.pid}"
LOG_FILE="${DSV41_LOG_FILE:-$TMP_DIR/dsv41_server.log}"
SKIP_PREFLIGHT="${DSV41_SKIP_PREFLIGHT:-0}"
READY_TIMEOUT_S="${DSV41_READY_TIMEOUT_S:-300}"

mkdir -p "$TMP_DIR" "$(dirname "$PID_FILE")" "$(dirname "$LOG_FILE")"

if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE" 2>/dev/null || true)
    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        echo "FAIL: server already running with PID $OLD_PID (see $PID_FILE)" >&2
        exit 1
    fi
    rm -f "$PID_FILE"
fi

if [ "$MOCK_MODE" = "0" ] && [ "$SKIP_PREFLIGHT" != "1" ]; then
    bash "$SCRIPT_DIR/preflight_check.sh"
fi

export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$REPO_ROOT"
export DSV41_TMP_DIR="$TMP_DIR"

CMD=(
    "$PYTHON_BIN"
    "$SCRIPT_DIR/dsv41_openai_server.py"
    "--strict-aot"
    "--host" "$HOST"
    "--port" "$PORT"
)
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

if [ "$FOREGROUND" = "1" ]; then
    exec "${CMD[@]}"
fi

nohup "${CMD[@]}" >"$LOG_FILE" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" >"$PID_FILE"
echo "Started DeepSeek-V4.1-Flash server (PID=$SERVER_PID, host=$HOST, port=$PORT, log=$LOG_FILE)"

# Poll /health until ready=true or process exits
HEALTH_URL="http://127.0.0.1:${PORT}/health"
DEADLINE=$(( $(date +%s) + READY_TIMEOUT_S ))
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "FAIL: server process $SERVER_PID exited prematurely; tail of $LOG_FILE:" >&2
        tail -n 40 "$LOG_FILE" >&2 || true
        rm -f "$PID_FILE"
        exit 1
    fi
    READY_FLAG=$("$PYTHON_BIN" -c '
import json, sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=2) as r:
        data = json.loads(r.read().decode("utf-8"))
        print("READY" if data.get("ready") else "STARTING")
except Exception:
    print("WAIT")
' "$HEALTH_URL" 2>/dev/null || echo "WAIT")
    if [ "$READY_FLAG" = "READY" ]; then
        echo "OK: server is READY at $HEALTH_URL (PID=$SERVER_PID)"
        exit 0
    fi
    sleep 1
done

echo "FAIL: timed out after ${READY_TIMEOUT_S}s waiting for $HEALTH_URL; check $LOG_FILE" >&2
exit 1
