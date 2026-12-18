#!/usr/bin/env bash
# Gracefully stop the DeepSeek-V4.1-Flash server and verify 4-card CMM teardown.
#
# Usage:
#   bash stop_server.sh [-h|--help]
#
# Environment variables:
#   DSV41_TMP_DIR           Temp/barrier directory (default: /tmp/dsv41_deploy)
#   DSV41_PID_FILE          PID file path (default: <TMP_DIR>/dsv41_server.pid)
#   DSV41_STOP_TIMEOUT_S    Graceful SIGTERM wait timeout in seconds (default: 30)
#   DSV41_SMI_BIN           Path to axcl-smi (default: /usr/local/axhelix/bin/axcl-smi)
#   DSV41_MAX_IDLE_CMM_MIB  Expected baseline CMM limit per card in MiB (default: 512)
#   DSV41_PYTHON            Python interpreter for CMM parsing (default: python3)
#   DSV41_SKIP_SMI          Set to 1 to skip post-stop CMM verification (default: 0)

set -euo pipefail

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
}

for arg in "$@"; do
    case "$arg" in
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            usage >&2
            exit 2
            ;;
    esac
done

TMP_DIR="${DSV41_TMP_DIR:-/tmp/dsv41_deploy}"
PID_FILE="${DSV41_PID_FILE:-$TMP_DIR/dsv41_server.pid}"
STOP_TIMEOUT_S="${DSV41_STOP_TIMEOUT_S:-30}"
SMI_BIN="${DSV41_SMI_BIN:-/usr/local/axhelix/bin/axcl-smi}"
MAX_IDLE_CMM_MIB="${DSV41_MAX_IDLE_CMM_MIB:-512}"
PYTHON_BIN="${DSV41_PYTHON:-python3}"
SKIP_SMI="${DSV41_SKIP_SMI:-0}"

if [ ! -f "$PID_FILE" ]; then
    echo "Server PID file not found ($PID_FILE); nothing to stop."
else
    PID=$(cat "$PID_FILE" 2>/dev/null || true)
    if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
        echo "Sending SIGTERM to PID $PID for clean AXCCL & CMM teardown..."
        kill -TERM "$PID" 2>/dev/null || true
        WAITED=0
        while kill -0 "$PID" 2>/dev/null && [ "$WAITED" -lt "$STOP_TIMEOUT_S" ]; do
            sleep 1
            WAITED=$((WAITED + 1))
        done
        if kill -0 "$PID" 2>/dev/null; then
            echo "WARN: PID $PID still alive after ${STOP_TIMEOUT_S}s; sending SIGKILL..." >&2
            kill -KILL "$PID" 2>/dev/null || true
            sleep 1
        else
            echo "OK: PID $PID exited cleanly in ${WAITED}s"
        fi
    else
        echo "PID ${PID:-<empty>} is not running; cleaning stale PID file."
    fi
    rm -f "$PID_FILE"
fi

if [ "$SKIP_SMI" = "1" ] || [ ! -x "$SMI_BIN" ]; then
    echo "Skipping axcl-smi CMM check (DSV41_SKIP_SMI=$SKIP_SMI)."
    exit 0
fi

sleep 1
CMM_STATUS=$("$SMI_BIN" 2>&1 | "$PYTHON_BIN" -c '
import re, sys
limit = int(sys.argv[1])
text = sys.stdin.read()
vals = [int(m.group(1)) for m in re.finditer(r"(\d+)\s*MiB\s*/\s*\d+\s*MiB", text)]
bad = [v for v in vals if v > limit]
if not vals:
    print("NO_CMM_PARSED")
elif bad:
    print(f"LEAK_OR_BUSY={vals} (limit={limit})")
else:
    print(f"BASELINE_OK={vals}")
' "$MAX_IDLE_CMM_MIB")

case "$CMM_STATUS" in
    BASELINE_OK=*)
        echo "OK: 4-card CMM returned to baseline ($CMM_STATUS)"
        ;;
    *)
        echo "FAIL: CMM did not return to baseline: $CMM_STATUS" >&2
        exit 1
        ;;
esac
